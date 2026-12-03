"""SM100/SM103 CuTe DSL exact TopK block selection kernel for the MSA indexer.

Input: the dense ``topk_score [total_q, kv_block_stride]`` written by the
indexer score GEMM, stored as FP32 or FP16 on a 16-byte-aligned base
with a row stride that is a multiple of 32 scores.  Every slot TopK reads holds
a non-NaN value; FP16 rounding overflow may store an infinity.
Output: ``topk_idx [total_q, 128]`` int32 and ``topk_length [total_q]`` int32.

Rows come from one of two launch forms. ``__call__`` takes ``batch``
requests through ``cu_seqlens_q`` / ``cu_seqlens_k`` (bottom-right causal:
row ``i`` of request ``b`` sees ``seq_k - seq_q + i + 1`` tokens).
``select_rows`` takes ``num_rows`` flat rows with a per-row table
``row_visible_blocks [num_rows]`` int32 (row ``r`` reads score row ``r`` and
writes output row ``r``); the table may be read before the PDL wait.

For a query row with ``V`` visible blocks, TopK ranks the blocks ``[0, V - 1)``
by their exact stored score (FP16 compares as its exact FP32 widening, -0.0
ties +0.0, infinities are ordinary values), keeps the lowest block ids among
exact ties, and always selects the forced blocks: ``[0, init_blocks)``,
``[V - local_blocks, V - 1)`` and the frontier block ``V - 1``.  The
``128 - init_blocks - local_blocks`` winners are written in ascending block
id between the forced init blocks and the forced local blocks, the frontier
last; ``topk_length`` is ``min(V, 128)``.  The forced blocks of ``[0, V - 1)``
must hold a score strictly below every other block's (the score GEMM stores
the sentinel there and saturates FP16 scores to the finite range), so ranking
never picks one.  No slot at or beyond ``V - 1`` is read for
ranking.  Rows with ``V <= 128`` take every visible block: each selector
emits them at entry without reading a score.

The launch picks one of the exact selectors below from the public launch row
count (``batch * max_seqlen_q`` or ``num_rows``), the score-row stride and the
queried device occupancy (the Q8KV4 forward also enables the few-row and
split-row selectors below, see ``few_row_selector``, ``stage_row_in_smem``
and ``few_row_bulk_rows``):

* Warp per row (``_WarpRowSelector``), for launches with at least
  1/``WARP_ROW_OCCUPANCY_DIV`` of the resident-warp capacity in rows: a bound
  pass over 256 disjoint group maxima yields a lower bound of the 127th score,
  a filter pass compacts the survivors, and an exact threshold descent ranks
  them.
* Staged row (``_BulkRowSelector``), for FP32 launches in that range but below
  one warp-path wave: one bulk copy stages each row in shared memory and the
  same bound / filter / exact-rank stages run on the staged copy.
* Radix CTA (``InferenceIndexerTopkSm100.kernel``) for smaller launches: one
  row per CTA (doubled threads for the smallest launches) or, for larger
  ones, two rows per CTA.  An 11/8/8/5-bit (FP32) or lossless 11/5-bit (FP16)
  radix select over order-preserving keys keeps block-id bitmaps, and one
  packed scan emits the winners in order.  One-row FP32 CTAs rank a tie
  bucket of at most one warp after the second digit pairwise instead of
  running the last two digits.
* Few rows (``_FewRowSelector``, ``few_row_selector``): one CTA per query row
  holds the row's order keys in registers (key slots per thread by the
  score-row stride) and runs a bound / histogram / rank chain of CTA
  barriers, for launches with few query rows; with ``few_row_bulk_rows`` also
  128-thread CTAs (4 to 16 keys per thread by the score-row stride) for FP32
  4096-tier launches below the bulk cutoff.
* Split row (``_SplitRowSelector``, ``stage_row_in_smem``): the staged-row
  selector with its two row-length passes split over several warps, for
  decode-sized FP32 launches on long rows (16384-tier strides above 10240
  blocks or more rows than SMs); with ``few_row_bulk_rows`` also for FP32
  4096-tier launches on rows longer than 2048 blocks below the bulk cutoff
  and 8192-tier launches past it, and for row-table launches of more rows
  than one wave of the many-row few-row CTAs (4096 tier: four per SM; 8192
  tier: three per SM). The four-warp CTA's filter pass hands each warp a
  contiguous run of 256-score batches.

The 65536-block tier (1M KV tokens) keeps its FP32 rows in global memory (a
row exceeds one CTA's shared memory): it launches the warp-per-row selector
or one-row radix CTAs only.  Launches whose forced blocks fill all 128 slots
(``init_blocks + local_blocks == 128``) run one-row radix CTAs on every tier.

Constraints, validated by the host interface: Hq=16, block_size=16, TopK=128,
local_blocks >= 1 and init_blocks + local_blocks <= 128, causal, at most
``max_kv_blocks`` visible blocks per row, a score-row stride of at most
``max_kv_blocks`` for FP16 scores (FP32 score rows may be longer), and fewer
than 2**31 score elements in the launch.  Device
capacities are compile-time constants of the generated code: build the
selector under the CUDA device that owns the scores.
"""

import enum
from dataclasses import dataclass
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.utils.smem_allocator import SmemAllocator
import cuda.bindings.driver as cuda
import cuda.bindings.runtime as cuda_runtime


def _float_as_uint32(value: cutlass.Float32) -> cutlass.Uint32:
    """Return the IEEE-754 bits of an FP32 register."""

    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, value.ir_value()))


def _half_as_uint16(value: cutlass.Float16) -> cutlass.Uint16:
    """Return the IEEE-754 bits of an FP16 register."""

    return cutlass.Uint16(llvm.bitcast(cutlass.Uint16.mlir_type, value.ir_value()))


def _global_address(pointer, *, loc=None, ip=None) -> cutlass.Int64:
    """Return the integer address of a global-memory pointer."""

    return cutlass.Int64(
        llvm.ptrtoint(cutlass.Int64.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )


@cutlass.dsl_user_op
def _load_global_v4_b32(
    address: cutlass.Int64,
    *,
    loc=None,
    ip=None,
):
    """Load four 32-bit words from one 16-byte-aligned global address."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type, word_type, word_type, word_type]),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(word_type, result, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [3], loc=loc, ip=ip)),
    )


@cutlass.dsl_user_op
def _load_global_v4_b32_if(
    address: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """``_load_global_v4_b32`` when ``valid`` is nonzero, else four zeros."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type, word_type, word_type, word_type]),
        [address.ir_value(loc=loc, ip=ip), valid.ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $5, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
        "@p ld.global.v4.u32 {$0, $1, $2, $3}, [$4];\n\t}",
        "=r,=r,=r,=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(word_type, result, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [3], loc=loc, ip=ip)),
    )


@cutlass.dsl_user_op
def _store_shared_v4_b32(
    address: cutlass.Int32,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store four 32-bit words at one 16-byte-aligned shared address."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _prefetch_l2_bulk(
    address: cutlass.Int64,
    size: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Hint an asynchronous L2 prefetch of ``size`` bytes (16-byte multiple)."""

    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), size.ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _hmax2(
    lhs: cutlass.Uint32,
    rhs: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Packed FP16 maximum of two f16x2 words (exact: returns stored halves)."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [lhs.ir_value(loc=loc, ip=ip), rhs.ir_value(loc=loc, ip=ip)],
            "max.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _find_nth_set_bit(
    mask: cutlass.Uint32,
    rank: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Return the bit position of the one-based ``rank``-th set bit."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                mask.ir_value(loc=loc, ip=ip),
                cutlass.Uint32(0).ir_value(loc=loc, ip=ip),
                rank.ir_value(loc=loc, ip=ip),
            ],
            "fns.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _shared_max_u32(
    pointer,
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Atomically raise a shared word to ``value`` (unsigned maximum)."""

    address = cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.max.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _shared_increment_if_equal(
    pointer,
    lhs: cutlass.Int32,
    rhs: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Atomically add one to a shared word when ``lhs == rhs`` (predicated)."""

    address = cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            lhs.ir_value(loc=loc, ip=ip),
            rhs.ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.eq.s32 p, $1, $2;\n\t"
        "@p red.shared.add.u32 [$0], 1;\n\t}",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_scan_inclusive(
    value: cutlass.Int32,
    lane_idx: cutlass.Int32,
    width: cutlass.Constexpr[int],
) -> cutlass.Int32:
    mask = cutlass.const_expr(((1 << width) - 1) & 0xFFFFFFFF)
    # ``width`` is a compile-time power of two; the log2(width) shuffle steps
    # unroll at trace time.
    for step in cutlass.range_constexpr(int(width).bit_length() - 1):
        offset = 1 << step
        other = cute.arch.shuffle_sync_up(
            value,
            offset,
            mask=mask,
            mask_and_clamp=0,
        )
        if lane_idx >= offset:
            value = value + other
    return value


def _uint32_as_float(value: cutlass.Uint32) -> cutlass.Float32:
    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, value.ir_value()))


def _uint16_as_half(value: cutlass.Uint16) -> cutlass.Float16:
    return cutlass.Float16(llvm.bitcast(cutlass.Float16.mlir_type, value.ir_value()))


@cute.jit
def _ordered_key32(value: cutlass.Float32) -> cutlass.Uint32:
    """Order-preserving FP32 key; -0.0 and +0.0 share one key."""

    bits = _float_as_uint32(value)
    sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Uint32(31))
    key = bits ^ (sign_fill | cutlass.Uint32(0x80000000))
    if key == cutlass.Uint32(0x7FFFFFFF):
        key = cutlass.Uint32(0x80000000)
    return key


@cute.jit
def _key16_from_bits(bits: cutlass.Uint32) -> cutlass.Uint32:
    """Order-preserving key of raw FP16 bits in [15:0]; -0.0 ties +0.0."""

    sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Uint32(15))
    key = (bits ^ (sign_fill | cutlass.Uint32(0x8000))) & cutlass.Uint32(0xFFFF)
    if key == cutlass.Uint32(0x7FFF):
        key = cutlass.Uint32(0x8000)
    return key


@cute.jit
def _ordered_key16(value: cutlass.Float16) -> cutlass.Uint32:
    """Order-preserving 16-bit FP16 key; -0.0 and +0.0 share one key."""

    return _key16_from_bits(cutlass.Uint32(_half_as_uint16(value)))


@cute.jit
def _key32_to_float(key: cutlass.Uint32) -> cutlass.Float32:
    """Inverse of the FP32 key transform (for keys of non-NaN values)."""

    bits = key ^ cutlass.Uint32(0xFFFFFFFF)
    if key >= cutlass.Uint32(0x80000000):
        bits = key ^ cutlass.Uint32(0x80000000)
    return _uint32_as_float(bits)


@cute.jit
def _key16_to_float(key: cutlass.Uint32) -> cutlass.Float32:
    """Inverse of the FP16 key transform, widened exactly to FP32."""

    bits = (key ^ cutlass.Uint32(0xFFFF)) & cutlass.Uint32(0xFFFF)
    if key >= cutlass.Uint32(0x8000):
        bits = key ^ cutlass.Uint32(0x8000)
    return _uint16_as_half(cutlass.Uint16(bits)).to(cutlass.Float32)


# The warp-per-row selector takes launches with at least
# 1/WARP_ROW_OCCUPANCY_DIV of the device's resident-warp capacity in rows.
WARP_ROW_OCCUPANCY_DIV = 8
# Rows (warps) per CTA of the warp-per-row selector.
WARP_ROW_CTA_WARPS = 4
# Registers per thread assumed for the warp-path kernel when sizing its
# resident wave (the staged-row cutoff).
WARP_ROW_REG_BUDGET = 48
# Registers per thread assumed for the warp-path kernel when sizing the
# next-wave L2 prefetch distance (a mismatch only costs an early/late hint).
WARP_ROW_PREFETCH_REGS = 56
# Bitmap words from which (the 32768- and 65536-block tiers) the SM103
# warp-per-row selector streams its rows with deeper per-warp batches.
LONG_ROW_BITMAP_WORDS = 1024
# SM103 FP32 row-table launches of the 65536-block tier past HYBRID_MIN_WAVES
# waves of regular one-row radix CTAs may split their rows by length: rows of
# at least this many visible blocks run one-row radix CTAs (few resident rows,
# so the later passes over each long row hit L2), the shorter rows keep the
# warp-per-row grid (no per-row CTA barriers or tier-sized bitmap work).
HYBRID_RADIX_MIN_BLOCKS = 8192
HYBRID_MIN_WAVES = 4
# The split applies only when at least half of HYBRID_SAMPLE_ROWS rows sampled
# evenly over the launch's row table are short: the radix grid starts after the
# warp grid's longest short row, which pays off only when the warp grid takes
# most of the launch's rows off the radix CTAs. Both grids evaluate the same
# sample of the plan's row table before their PDL waits, so every row is
# selected by exactly one of them.
HYBRID_SAMPLE_ROWS = 256


@cutlass.dsl_user_op
def _hge_byte(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    thr2: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Bit 2k+h set iff FP16 half h of ``wk`` >= the packed FP16 threshold.

    ``set.ge.u32.f16x2`` writes 0xffff per true half; masking word k with
    0x00010001 << 2k leaves its low/high results at bits 2k / 16+2k, and the
    high results are folded down by 15 into bits 2k+1.  Bits above 7 may be
    set (callers store the low byte or mask it)."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                w0.ir_value(loc=loc, ip=ip),
                w1.ir_value(loc=loc, ip=ip),
                w2.ir_value(loc=loc, ip=ip),
                w3.ir_value(loc=loc, ip=ip),
                thr2.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b32 r0, r1, r2, r3;\n"
            "set.ge.u32.f16x2 r0, $1, $5;\n"
            "set.ge.u32.f16x2 r1, $2, $5;\n"
            "set.ge.u32.f16x2 r2, $3, $5;\n"
            "set.ge.u32.f16x2 r3, $4, $5;\n"
            "and.b32 r0, r0, 0x00010001;\n"
            "and.b32 r1, r1, 0x00040004;\n"
            "and.b32 r2, r2, 0x00100010;\n"
            "and.b32 r3, r3, 0x00400040;\n"
            "or.b32 r0, r0, r1;\n"
            "or.b32 r2, r2, r3;\n"
            "or.b32 r0, r0, r2;\n"
            "shr.b32 r1, r0, 15;\n"
            "or.b32 $0, r0, r1;\n"
            "}",
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _fge_byte(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    v4: cutlass.Float32,
    v5: cutlass.Float32,
    v6: cutlass.Float32,
    v7: cutlass.Float32,
    thr: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Bit k set iff FP32 score ``vk`` >= ``thr`` (exact IEEE comparison).

    ``set.ge.u32.f32`` writes an all-ones mask per true comparison, so each
    score costs one compare and one masked merge."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                v0.ir_value(loc=loc, ip=ip),
                v1.ir_value(loc=loc, ip=ip),
                v2.ir_value(loc=loc, ip=ip),
                v3.ir_value(loc=loc, ip=ip),
                v4.ir_value(loc=loc, ip=ip),
                v5.ir_value(loc=loc, ip=ip),
                v6.ir_value(loc=loc, ip=ip),
                v7.ir_value(loc=loc, ip=ip),
                thr.ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b32 r0, r1, r2, r3, r4, r5, r6, r7;\n"
            "set.ge.u32.f32 r0, $1, $9;\n"
            "set.ge.u32.f32 r1, $2, $9;\n"
            "set.ge.u32.f32 r2, $3, $9;\n"
            "set.ge.u32.f32 r3, $4, $9;\n"
            "set.ge.u32.f32 r4, $5, $9;\n"
            "set.ge.u32.f32 r5, $6, $9;\n"
            "set.ge.u32.f32 r6, $7, $9;\n"
            "set.ge.u32.f32 r7, $8, $9;\n"
            "and.b32 r0, r0, 1;\n"
            "and.b32 r1, r1, 2;\n"
            "and.b32 r2, r2, 4;\n"
            "and.b32 r3, r3, 8;\n"
            "and.b32 r4, r4, 16;\n"
            "and.b32 r5, r5, 32;\n"
            "and.b32 r6, r6, 64;\n"
            "and.b32 r7, r7, 128;\n"
            "or.b32 r0, r0, r1;\n"
            "or.b32 r2, r2, r3;\n"
            "or.b32 r4, r4, r5;\n"
            "or.b32 r6, r6, r7;\n"
            "or.b32 r0, r0, r2;\n"
            "or.b32 r4, r4, r6;\n"
            "or.b32 $0, r0, r4;\n"
            "}",
            "=r,f,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _fmax3(
    a: cutlass.Float32,
    b: cutlass.Float32,
    c: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """Three-input FP32 maximum (exact; stored scores are never NaN)."""

    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                a.ir_value(loc=loc, ip=ip),
                b.ir_value(loc=loc, ip=ip),
                c.ir_value(loc=loc, ip=ip),
            ],
            "max.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


_SORT4_NETWORK = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))


@cute.jit
def _bin_shift(key_range: cutlass.Uint32) -> cutlass.Uint32:
    """Smallest shift mapping ``[0, key_range]`` onto at most 256 bins."""

    bits = cutlass.Uint32(32) - cutlass.Uint32(cute.arch.clz(key_range))
    shift = cutlass.Uint32(0)
    if bits > cutlass.Uint32(8):
        shift = bits - cutlass.Uint32(8)
    return shift


@cute.jit
def _hist_add(sHistRow: cute.Tensor, bin_idx: cutlass.Int32):
    # Bin b lives at word (b % 8) * 32 + b // 8 so that the descending
    # per-lane chunk reads of ``_find_bin`` are bank-conflict free.
    phys = ((bin_idx & cutlass.Int32(7)) << cutlass.Int32(5)) + (
        bin_idx >> cutlass.Int32(3)
    )
    cute.arch.atomic_add(
        (sHistRow.iterator + phys).llvm_ptr,
        cutlass.Int32(1),
        sem="relaxed",
        scope="cta",
    )


@cute.jit
def _find_bin(
    sHistRow: cute.Tensor,
    need: cutlass.Int32,
    lane: cutlass.Int32,
):
    """Return (bin, count above bin, bin count) of the ``need``-th largest."""

    # Lane l owns bins 8c .. 8c+7 of chunk c = 31 - l, so ascending lanes
    # visit the bins in descending key order.
    chunk = cutlass.Int32(31) - lane
    counts = cute.make_rmem_tensor((8,), cutlass.Int32)
    local = cutlass.Int32(0)
    for i in cutlass.range_constexpr(8):
        count = sHistRow[i * 32 + chunk]
        counts[i] = count
        local = local + count
    inclusive = _warp_scan_inclusive(local, lane, 32)
    exclusive = inclusive - local
    crossing = exclusive < need and inclusive >= need
    owner = cutlass.Int32(
        cute.arch.bfind(cutlass.Uint32(cute.arch.vote_ballot_sync(crossing)))
    )
    running = exclusive
    found_bin = cutlass.Int32(0)
    found_above = cutlass.Int32(0)
    found_count = cutlass.Int32(0)
    for k in cutlass.range_constexpr(8):
        count = counts[7 - k]
        if running < need and running + count >= need:
            found_bin = chunk * cutlass.Int32(8) + cutlass.Int32(7 - k)
            found_above = running
            found_count = count
        running = running + count
    found_bin = cute.arch.shuffle_sync(found_bin, owner)
    found_above = cute.arch.shuffle_sync(found_above, owner)
    found_count = cute.arch.shuffle_sync(found_count, owner)
    return found_bin, found_above, found_count


@cute.jit
def _idx_at(
    from_list: cutlass.Constexpr[bool],
    pos: cutlass.Int32,
    sIdxRow: cute.Tensor,
) -> cutlass.Int32:
    if cutlass.const_expr(from_list):
        return cutlass.Int32(sIdxRow[pos])
    return pos


# Score rows of at most this many blocks fit one CTA's shared memory as FP32;
# the 65536-block tier selects its rows from global memory.
SHARED_ROW_MAX_BLOCKS = 32768
# SM103 FP32 row-table launches of the 65536-block tier (1M-token capacity)
# below this many rows select every row on one doubled-thread (1024-thread)
# radix CTA; larger launches use the regular one-row radix CTAs. Default of
# the constructor's ``wide_one_row_max_rows``: each indexer forward sets its
# own cutoff (the Q8KV4 forward keeps this one).
WIDE_ONE_ROW_MAX_ROWS = 0
# ... and launches of at most this many waves of one solo doubled-thread CTA
# per SM run the solo variant.
SOLO_ONE_ROW_WAVES = 2
# SM103 65536-block FP32 one-row CTAs: rows of at least this many ranked
# 32-block words first bound the selection threshold from below by the
# need-th largest word maximum (at least ``need`` distinct scores reach it),
# so the radix digits only visit the words whose maximum reaches the bound
# instead of every score of the row. Default of the constructor's
# ``word_prefilter_min_words``, set per indexer forward like the row cutoff.
WORD_PREFILTER_MIN_WORDS = 1024
# ... and their bounded candidate pass reads this many reaching words per
# warp trip.
BOUNDED_WORD_BATCH = 4
# SM103 65536-block FP32 one-row CTAs (row-table and request launches): a row
# whose eligible blocks fit the CTA's threads times its short-row key slots
# is selected by the register-resident few-row body (``_FewRowSelector``)
# instead of the radix chain the tier implies; rows at most TopK long emit,
# longer rows keep the radix chain. Each row takes exactly one path, chosen
# by its own visible blocks. Solo CTAs (one per SM, 64 registers per thread)
# hold SHORT_ROW_SOLO_KEYS slots per thread with the narrower live widths
# SHORT_ROW_SOLO_LIVE_KEYS, the regular CTAs (512 threads, 32 registers)
# SHORT_ROW_REGULAR_KEYS slots with SHORT_ROW_REGULAR_LIVE_KEYS, the doubled
# CTAs (1024 threads, 32 registers) SHORT_ROW_DOUBLED_KEYS slots with
# SHORT_ROW_DOUBLED_LIVE_KEYS: one width, so their long rows keep the
# register-bound radix chain; the hybrid's radix grid keeps the radix chain
# for every row.
SHORT_ROW_SOLO_KEYS = 16
SHORT_ROW_SOLO_LIVE_KEYS = (1, 2, 8)
SHORT_ROW_REGULAR_KEYS = 8
SHORT_ROW_REGULAR_LIVE_KEYS = (1, 2, 4)
SHORT_ROW_DOUBLED_KEYS = 1
SHORT_ROW_DOUBLED_LIVE_KEYS = ()


@cute.jit
def _request_rows(
    mCuSeqlensQ: Optional[cute.Tensor],
    mCuSeqlensK: Optional[cute.Tensor],
    batch_idx: cutlass.Int32,
    num_rows: cutlass.Int32,
):
    """``(q_start, seq_q, seq_k)`` of launch request ``batch_idx``.

    A row-table launch (no ``cu_seqlens``) is one request of ``num_rows``
    flat rows whose visible blocks come from the table; ``seq_k`` is unused.
    """

    q_start = cutlass.Int32(0)
    seq_q = num_rows
    seq_k = cutlass.Int32(0)
    if cutlass.const_expr(mCuSeqlensQ is not None):
        q_start = mCuSeqlensQ[batch_idx]
        seq_q = mCuSeqlensQ[batch_idx + cutlass.Int32(1)] - q_start
        k_start = mCuSeqlensK[batch_idx]
        seq_k = mCuSeqlensK[batch_idx + cutlass.Int32(1)] - k_start
    return q_start, seq_q, seq_k


@cute.jit
def _row_visible_blocks(
    mRowVisibleBlocks: Optional[cute.Tensor],
    q_start: cutlass.Int32,
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    q_local: cutlass.Int32,
    block_size: cutlass.Constexpr[int],
) -> cutlass.Int32:
    """Visible blocks of row ``q_start + q_local``: its row-table entry, or
    bottom-right causal over the request's ``seq_q`` rows and ``seq_k`` tokens.

    Branch-free for rows outside ``[0, seq_q)`` too (callers discard the
    value): the table lookup is clamped into the launch's rows.
    """

    if cutlass.const_expr(mRowVisibleBlocks is not None):
        row = q_local
        if row > seq_q - cutlass.Int32(1):
            row = seq_q - cutlass.Int32(1)
        if row < cutlass.Int32(0):
            row = cutlass.Int32(0)
        return mRowVisibleBlocks[q_start + row]
    visible_tokens = seq_k - seq_q + q_local + cutlass.Int32(1)
    if visible_tokens < cutlass.Int32(0):
        visible_tokens = cutlass.Int32(0)
    if visible_tokens > seq_k:
        visible_tokens = seq_k
    return cute.ceil_div(visible_tokens, block_size)


@cute.jit
def _short_row_majority(
    mRowVisibleBlocks: cute.Tensor,
    num_rows: cutlass.Int32,
    lane: cutlass.Int32,
) -> cutlass.Boolean:
    """Whether at least half of ``HYBRID_SAMPLE_ROWS`` rows sampled evenly over
    the launch's ``num_rows`` row-table entries have fewer than
    ``HYBRID_RADIX_MIN_BLOCKS`` visible blocks. One full warp calls it and
    every lane gets the same answer. Reads only the plan's row table, so it
    may run before the PDL wait."""

    short_rows = cutlass.Int32(0)
    for item in cutlass.range_constexpr(HYBRID_SAMPLE_ROWS // 32):
        sample = cutlass.Int32(item * 32) + lane
        row = (sample * num_rows) // cutlass.Int32(HYBRID_SAMPLE_ROWS)
        is_short = mRowVisibleBlocks[row] < cutlass.Int32(HYBRID_RADIX_MIN_BLOCKS)
        short_rows = short_rows + cutlass.Int32(
            cute.arch.popc(cutlass.Uint32(cute.arch.vote_ballot_sync(is_short)))
        )
    return short_rows * cutlass.Int32(2) >= cutlass.Int32(HYBRID_SAMPLE_ROWS)


@cute.jit
def _store_short_row(
    mTopkIdx: cute.Tensor,
    mTopkLength: cute.Tensor,
    q_global: cutlass.Int32,
    visible_blocks: cutlass.Int32,
    lane: cutlass.Int32,
    topk: cutlass.Constexpr[int],
):
    """One warp emits a row of at most ``topk`` visible blocks: every block id
    ascending (the frontier ``visible_blocks - 1`` last), then -1 padding.

    Lane ``l`` writes slots ``[l * per_lane, (l + 1) * per_lane)`` with one
    vector store; the output row starts 16-byte aligned (aligned base, row
    stride of ``topk`` int32).
    """

    per_lane = cutlass.const_expr(topk // cute.arch.WARP_SIZE)
    if cutlass.const_expr(per_lane * cute.arch.WARP_SIZE != topk or per_lane % 4):
        raise ValueError("short-row emit needs TopK to be a multiple of 128")
    rOutput = cute.make_rmem_tensor((per_lane,), cutlass.Int32)
    slot_base = lane * cutlass.Int32(per_lane)
    for item in cutlass.range_constexpr(per_lane):
        slot = slot_base + cutlass.Int32(item)
        block_id = cutlass.Int32(-1)
        if slot < visible_blocks:
            block_id = slot
        rOutput[item] = block_id
    output_offset = cutlass.Int64(q_global) * cutlass.Int64(topk) + cutlass.Int64(
        slot_base
    )
    cute.arch.store(
        (mTopkIdx.iterator + output_offset).llvm_ptr,
        rOutput.load().ir_value(),
    )
    if lane == cutlass.Int32(0):
        mTopkLength[q_global] = visible_blocks


@cute.jit
def _store_forced_row(
    out_row: cute.Tensor,
    frontier: cutlass.Int32,
    lane: cutlass.Int32,
    topk: cutlass.Constexpr[int],
    init_blocks: cutlass.Constexpr[int],
    local_blocks: cutlass.Constexpr[int],
):
    """Forced ids of a ranked row (more than ``topk`` visible blocks, ``frontier = V - 1``): blocks
    ``[0, init_blocks)`` in slots ``[0, init_blocks)`` and the local window ``[V - local_blocks, V - 1)`` in
    slots ``[topk - local_blocks, topk - 1)``, so the winners (slots from ``init_blocks`` on) and the
    frontier (slot ``topk - 1``) complete one ascending row. One warp: lane ``l`` writes slots ``l, l + 32,
    ...`` of each run."""

    for base in cutlass.range_constexpr(0, init_blocks, 32):
        slot = cutlass.Int32(base) + lane
        if slot < cutlass.Int32(init_blocks):
            out_row[slot] = slot
    for base in cutlass.range_constexpr(0, local_blocks - 1, 32):
        offset = cutlass.Int32(base) + lane
        if offset < cutlass.Int32(local_blocks - 1):
            out_row[cutlass.Int32(topk - local_blocks) + offset] = (
                frontier + cutlass.Int32(1 - local_blocks) + offset
            )


@cute.jit
def _store_forced_global(
    out_row: cutlass.Int64,
    frontier: cutlass.Int32,
    lane: cutlass.Int32,
    topk: cutlass.Constexpr[int],
    init_blocks: cutlass.Constexpr[int],
    local_blocks: cutlass.Constexpr[int],
):
    """``_store_forced_row`` into the output row at global address ``out_row``."""

    for base in cutlass.range_constexpr(0, init_blocks, 32):
        slot = cutlass.Int32(base) + lane
        if slot < cutlass.Int32(init_blocks):
            _store_global_b32(out_row + cutlass.Int64(slot) * cutlass.Int64(4), slot)
    for base in cutlass.range_constexpr(0, local_blocks - 1, 32):
        offset = cutlass.Int32(base) + lane
        if offset < cutlass.Int32(local_blocks - 1):
            _store_global_b32(
                out_row + cutlass.Int64(topk - local_blocks + offset) * cutlass.Int64(4),
                frontier + cutlass.Int32(1 - local_blocks) + offset,
            )


@cute.jit
def _run_bits(word_lo: cutlass.Int32, begin: cutlass.Int32, end: cutlass.Int32) -> cutlass.Uint32:
    """Bits of blocks ``[begin, end)`` inside the bitmap word of blocks ``[word_lo, word_lo + 32)``."""

    lo = begin - word_lo
    hi = end - word_lo
    if lo < cutlass.Int32(0):
        lo = cutlass.Int32(0)
    if hi > cutlass.Int32(32):
        hi = cutlass.Int32(32)
    bits = cutlass.Uint32(0)
    if hi > lo:
        bits = (cutlass.Uint32(0xFFFFFFFF) >> cutlass.Uint32(32 - (hi - lo))) << cutlass.Uint32(lo)
    return bits


@cute.jit
def _forced_word_bits(
    word_idx: cutlass.Int32,
    frontier: cutlass.Int32,
    init_blocks: cutlass.Constexpr[int],
    local_blocks: cutlass.Constexpr[int],
) -> cutlass.Uint32:
    """Forced blocks ``[0, init_blocks)`` and ``[frontier + 1 - local_blocks, frontier)`` in bitmap word
    ``word_idx``."""

    word_lo = word_idx * cutlass.Int32(32)
    bits = cutlass.Uint32(0)
    if cutlass.const_expr(init_blocks > 0):
        bits = bits | _run_bits(word_lo, cutlass.Int32(0), cutlass.Int32(init_blocks))
    if cutlass.const_expr(local_blocks > 1):
        bits = bits | _run_bits(word_lo, frontier + cutlass.Int32(1 - local_blocks), frontier)
    return bits


class _WarpRowSelector:
    """One query row per warp, read straight from global memory; no CTA barriers.

    Per row: an optional L2 prefetch, a bound pass over 256 disjoint group maxima
    (a lower bound of the 127th score), a filter pass into a survivor bitmap,
    ordered compaction into a survivor list, and an exact threshold descent
    with ordered emit.  Survivor sets above ``list_capacity`` resolve over the
    whole row instead.
    """

    def __init__(
        self,
        *,
        topk: int,
        block_size: int,
        max_kv_blocks: int,
        use_pdl: bool,
        max_threads_per_sm: int,
        max_smem_per_sm: int,
        max_regs_per_sm: int = 0,
        sm_count: int = 1,
        l2_bytes: int = 0,
        init_blocks: int = 0,
        local_blocks: int = 1,
        long_row_batches: bool = False,
        skip_from_blocks: int = 0,
    ):
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        # ``skip_from_blocks`` (> 0): rows of at least that many visible
        # blocks are left to the one-row radix grid launched after this one.
        self.skip_from_blocks = skip_from_blocks
        self.sm_count = max(1, sm_count)
        # Queried L2 capacity: row prefetches are hinted only while this
        # wave's and the next wave's rows fit in it together.
        self.l2_bytes = max(0, l2_bytes)
        self.need = topk - init_blocks - local_blocks
        self.block_size = block_size
        self.use_pdl = use_pdl
        self.bitmap_words = max_kv_blocks // 32
        self.row_warps = WARP_ROW_CTA_WARPS
        # Compacted survivor capacity per row; larger survivor sets resolve
        # exactly over the full row instead.
        self.list_capacity = 256
        # Adaptive radix descent bins (8 per lane).
        self.num_bins = 256
        # Group-maximum accumulators per lane in the bound pass.
        self.groups = 8
        # Scalar scores per lane in flight per step of the short-row FP32
        # bound pass.
        self.unroll = 16
        # 16-byte vector loads per lane in flight per FP32 bound-pass step,
        # and score chunks (two vectors each) per FP32 filter-pass step. A
        # row of the two longest tiers (up to 128 or 256 KiB) is streamed by
        # its one warp: twice the bytes in flight halve the dependent round
        # trips of the longest rows, which set the launch's tail. Shared
        # memory (the bitmaps), not registers, bounds these tiers' resident
        # CTAs. ``long_row_batches``: SM103 only; SM100 keeps the shallower
        # batches (eight vectors, two chunks).
        long_rows = long_row_batches and self.bitmap_words >= LONG_ROW_BITMAP_WORDS
        self.vec_unroll = 16 if long_rows else 8
        self.filter_unroll = 4 if long_rows else 2
        if self.bitmap_words % self.unroll != 0:
            raise ValueError("bitmap words must be a multiple of the filter unroll")
        warp_smem = 0
        for size in (
            self.bitmap_words * 4,
            self.num_bins * 4,
            self.list_capacity * 4,
            self.list_capacity * 2,
        ):
            warp_smem += (size + 127) // 128 * 128
        # Resident CTAs per SM assumed for the next-wave prefetch distance
        # (thread, shared-memory and register capacity limits).
        self.prefetch_ctas_per_sm = max(
            1,
            min(
                max_threads_per_sm // (self.row_warps * 32),
                max_smem_per_sm // (self.row_warps * warp_smem + 1024),
                (
                    max_regs_per_sm // (self.row_warps * 32 * WARP_ROW_PREFETCH_REGS)
                    if max_regs_per_sm > 0
                    else max_threads_per_sm // (self.row_warps * 32)
                ),
            ),
        )

    def _bound_batch_bytes(self, is_fp16: bool) -> int:
        """Bytes one bound-pass step keeps in flight per warp (16-byte lanes)."""

        return (4 if is_fp16 else self.vec_unroll) * 32 * 16

    # ------------------------------------------------------------------ keys
    @cute.jit
    def _load_key(
        self, mScoreRow: cute.Tensor, block_id: cutlass.Int32
    ) -> cutlass.Uint32:
        if cutlass.const_expr(mScoreRow.element_type == cutlass.Float16):
            return _ordered_key16(mScoreRow[block_id])
        return _ordered_key32(mScoreRow[block_id].to(cutlass.Float32))

    @cute.jit
    def _key_at(
        self,
        from_list: cutlass.Constexpr[bool],
        pos: cutlass.Int32,
        sKeysRow: cute.Tensor,
        mScoreRow: cute.Tensor,
    ) -> cutlass.Uint32:
        if cutlass.const_expr(from_list):
            return cutlass.Uint32(sKeysRow[pos])
        return self._load_key(mScoreRow, pos)

    @cute.jit
    def _clear_hist(self, sHistRow: cute.Tensor, lane: cutlass.Int32):
        # Two 16-byte stores per lane clear the row (it starts 16-byte
        # aligned: 128-byte allocation, row stride of num_bins words).
        zeros = cute.make_rmem_tensor((4,), cutlass.Int32)
        zeros.fill(cutlass.Int32(0))
        for i in cutlass.range_constexpr(self.num_bins // 128):
            zoff = cute.assume(
                lane * cutlass.Int32(4) + cutlass.Int32(i * 128), divby=4
            )
            cute.autovec_copy(
                zeros,
                cute.make_tensor(sHistRow.iterator + zoff, cute.make_layout((4,))),
            )

    @cute.jit
    def _resolve_and_store(
        self,
        from_list: cutlass.Constexpr[bool],
        count: cutlass.Int32,
        lo: cutlass.Uint32,
        hi: cutlass.Uint32,
        mScoreRow: cute.Tensor,
        sKeysRow: cute.Tensor,
        sIdxRow: cute.Tensor,
        sHistRow: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        prebuilt: cutlass.Constexpr[bool] = False,
    ):
        """Exact threshold descent over keys in ``[lo, hi]`` then ordered emit.

        With ``prebuilt`` the caller has already histogrammed all ``count``
        keys for round 0 (bins of ``[lo, hi]`` at this round's shift)."""

        is_fp16_keys = cutlass.const_expr(mScoreRow.element_type == cutlass.Float16)
        need = cutlass.Int32(self.need)
        above = cutlass.Int32(0)
        vstar = cutlass.Uint32(0)
        ties = cutlass.Int32(0)
        done = cutlass.Int32(0)
        # Each round either finishes or narrows the key range below
        # 2**shift with shift <= 24, 16, 8: four rounds always suffice.
        for _round in cutlass.range_constexpr(4):
            if done == cutlass.Int32(0):
                key_range = hi - lo
                if key_range == cutlass.Uint32(0):
                    vstar = lo
                    ties = need - above
                    done = cutlass.Int32(1)
                else:
                    # FP16 keys: the first round uses unit-width bins over
                    # [lo, lo + 254] plus one open-ended top bin, so stored
                    # infinities (or any far outlier) cannot coarsen the bins
                    # that hold the threshold.
                    clamp_round = cutlass.const_expr(is_fp16_keys and _round == 0)
                    shift = cutlass.Uint32(0)
                    if cutlass.const_expr(not clamp_round):
                        shift = _bin_shift(key_range)
                    if cutlass.const_expr(not (prebuilt and _round == 0)):
                        self._clear_hist(sHistRow, lane)
                        cute.arch.sync_warp()
                        for pos in range(lane, count, 32):
                            key = self._key_at(from_list, pos, sKeysRow, mScoreRow)
                            if key >= lo and key <= hi:
                                offset = (key - lo) >> shift
                                if cutlass.const_expr(clamp_round):
                                    if offset > cutlass.Uint32(self.num_bins - 1):
                                        offset = cutlass.Uint32(self.num_bins - 1)
                                _hist_add(sHistRow, cutlass.Int32(offset))
                    cute.arch.sync_warp()
                    found_bin, found_above, found_count = _find_bin(
                        sHistRow, need - above, lane
                    )
                    bin_lo = lo + (cutlass.Uint32(found_bin) << shift)
                    above = above + found_above
                    # Keys above ``hi`` are already counted in ``above``; the
                    # saturating form never wraps past 0xFFFFFFFF and the
                    # clamped top bin extends to ``hi``.
                    bin_span = (cutlass.Uint32(1) << shift) - cutlass.Uint32(1)
                    bin_hi = hi
                    if hi - bin_lo > bin_span:
                        bin_hi = bin_lo + bin_span
                    if cutlass.const_expr(clamp_round):
                        if found_bin == cutlass.Int32(self.num_bins - 1):
                            bin_hi = hi
                    if bin_hi == bin_lo:
                        # Single key value: exact threshold.
                        vstar = bin_lo
                        ties = need - above
                        done = cutlass.Int32(1)
                    elif above + found_count == need:
                        # The whole threshold bin is selected: no tie cut.
                        vstar = bin_lo - cutlass.Uint32(1)
                        ties = cutlass.Int32(0)
                        done = cutlass.Int32(1)
                    else:
                        if found_count <= cutlass.Int32(32):
                            # A threshold bin of at most one warp of keys is
                            # ranked pairwise: its keys are compacted into
                            # the consumed histogram row, and the lane holding
                            # the rank_need-th largest key fixes the threshold
                            # and its tie quota.
                            rank_need = need - above
                            p_lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
                            cute.arch.sync_warp()
                            p_fill = cutlass.Int32(0)
                            for p_base in range(0, count, 32):
                                p_pos = p_base + lane
                                p_key = cutlass.Uint32(0)
                                p_valid = p_pos < count
                                if p_valid:
                                    p_key = self._key_at(
                                        from_list, p_pos, sKeysRow, mScoreRow
                                    )
                                p_in = p_valid and p_key >= bin_lo and p_key <= bin_hi
                                p_bits = cutlass.Uint32(
                                    cute.arch.vote_ballot_sync(p_in)
                                )
                                if p_in:
                                    sHistRow[
                                        p_fill
                                        + cutlass.Int32(
                                            cute.arch.popc(p_bits & p_lt_mask)
                                        )
                                    ] = cutlass.Int32(p_key)
                                p_fill = p_fill + cutlass.Int32(cute.arch.popc(p_bits))
                            cute.arch.sync_warp()
                            own_key = cutlass.Uint32(0)
                            if lane < found_count:
                                own_key = cutlass.Uint32(sHistRow[lane])
                            n_gt = cutlass.Int32(0)
                            n_ge = cutlass.Int32(0)
                            for j in range(found_count):
                                other = cutlass.Uint32(sHistRow[j])
                                if other > own_key:
                                    n_gt = n_gt + cutlass.Int32(1)
                                if other >= own_key:
                                    n_ge = n_ge + cutlass.Int32(1)
                            owns = (
                                lane < found_count
                                and n_gt < rank_need
                                and n_ge >= rank_need
                            )
                            owner = cutlass.Int32(
                                cute.arch.bfind(
                                    cutlass.Uint32(cute.arch.vote_ballot_sync(owns))
                                )
                            )
                            vstar = cutlass.Uint32(
                                cute.arch.shuffle_sync(own_key, owner)
                            )
                            above = above + cute.arch.shuffle_sync(n_gt, owner)
                            ties = need - above
                            done = cutlass.Int32(1)
                            # The histogram row is cleared before reuse.
                            cute.arch.sync_warp()
                        else:
                            min_key = cutlass.Uint32(0xFFFFFFFF)
                            max_key = cutlass.Uint32(0)
                            for pos in range(lane, count, 32):
                                key = self._key_at(from_list, pos, sKeysRow, mScoreRow)
                                if key >= bin_lo and key <= bin_hi:
                                    if key < min_key:
                                        min_key = key
                                    if key > max_key:
                                        max_key = key
                            lo = cute.arch.warp_redux_sync(min_key, "umin")
                            hi = cute.arch.warp_redux_sync(max_key, "umax")

        # Ordered emit: positions ascend with block id.
        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        eq_seen = cutlass.Int32(0)
        # Winners fill the slots after the forced init blocks.
        out_pos = cutlass.Int32(self.init_blocks)
        for base in range(0, count, 32):
            pos = base + lane
            valid = pos < count
            key = cutlass.Uint32(0)
            if valid:
                key = self._key_at(from_list, pos, sKeysRow, mScoreRow)
            is_gt = valid and key > vstar
            is_eq = valid and key == vstar
            eq_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_eq))
            rank = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits & lt_mask))
            win = is_gt or (is_eq and rank < ties)
            win_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(win))
            slot = out_pos + cutlass.Int32(cute.arch.popc(win_bits & lt_mask))
            if win:
                mTopkIdx[(q_global, slot)] = _idx_at(from_list, pos, sIdxRow)
            eq_seen = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits))
            out_pos = out_pos + cutlass.Int32(cute.arch.popc(win_bits))
        if lane == cutlass.Int32(0):
            mTopkIdx[(q_global, self.topk - 1)] = eligible
            mTopkLength[q_global] = cutlass.Int32(self.topk)
        if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
            _store_forced_row(
                mTopkIdx[(q_global, None)], eligible, lane,
                self.topk, self.init_blocks, self.local_blocks,
            )

    @cute.jit
    def _gather_bin_keys(
        self,
        spans: cutlass.Constexpr[int],
        last_pos: cutlass.Int32,
        t_key: cutlass.Uint32,
        shift0: cutlass.Uint32,
        mScoreRow: cute.Tensor,
        sKeysRow: cute.Tensor,
        sIdxRow: cute.Tensor,
        sHistRow: cute.Tensor,
        lane: cutlass.Int32,
    ):
        """Gather survivor keys [0, last_pos] (at most ``spans`` warp spans) in
        one batch of clamped loads, store them and bin them for round 0."""

        is_fp16 = cutlass.const_expr(mScoreRow.element_type == cutlass.Float16)
        gathered = cute.make_rmem_tensor((spans,), cutlass.Uint32)
        for u in cutlass.range_constexpr(spans):
            pos = cutlass.Int32(u * 32) + lane
            if pos > last_pos:
                pos = last_pos
            gathered[u] = self._load_key(mScoreRow, cutlass.Int32(sIdxRow[pos]))
        for u in cutlass.range_constexpr(spans):
            pos = cutlass.Int32(u * 32) + lane
            if pos <= last_pos:
                key = gathered[u]
                sKeysRow[pos] = key
                offset = (key - t_key) >> shift0
                if cutlass.const_expr(is_fp16):
                    # FP16 round 0: unit bins plus one open top bin.
                    if offset > cutlass.Uint32(self.num_bins - 1):
                        offset = cutlass.Uint32(self.num_bins - 1)
                _hist_add(sHistRow, cutlass.Int32(offset))

    # ------------------------------------------------------------ row select
    @cute.jit
    def _select_row(
        self,
        mScoreRow: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        sBitmapRow: cute.Tensor,
        sHistRow: cute.Tensor,
        sKeysRow: cute.Tensor,
        sIdxRow: cute.Tensor,
        lane: cutlass.Int32,
        mTopkScore: cute.Tensor,
        wave_rows: cutlass.Int32,
        inflight_rows: cutlass.Int32,
        first_wave: cutlass.Boolean,
        has_next: cutlass.Boolean,
    ):
        is_fp16 = cutlass.const_expr(mScoreRow.element_type == cutlass.Float16)
        groups = cutlass.const_expr(self.groups)
        unroll = cutlass.const_expr(self.unroll)
        span = cutlass.const_expr(self.unroll * 32)
        capacity = cutlass.const_expr(self.list_capacity)
        elem_bytes = cutlass.const_expr(2 if is_fp16 else 4)
        batch_bytes = cutlass.const_expr(2 * self._bound_batch_bytes(is_fp16))

        # ---- 0. L2 prefetch: lane 0 hints a first-wave row's 16-byte-aligned
        # prefix of [0, eligible) with one bulk prefetch; later waves' rows
        # are hinted one wave earlier (after step 2).  Rows of at most two
        # bound-pass batches are not hinted, and hints are issued only while
        # twice the rows in flight fit in L2, so a first wave does not evict
        # lines its filter pass re-reads.
        if first_wave and lane == cutlass.Int32(0):
            prefix_bytes = (eligible * cutlass.Int32(elem_bytes)) & cutlass.Int32(-16)
            if prefix_bytes > cutlass.Int32(batch_bytes):
                if cutlass.Int64(prefix_bytes) * cutlass.Int64(
                    inflight_rows
                ) * cutlass.Int64(2) <= cutlass.Int64(self.l2_bytes):
                    _prefetch_l2_bulk(_global_address(mScoreRow.iterator), prefix_bytes)

        # ---- 1. bound pass: float group maxima over [0, eligible).
        acc = cute.make_rmem_tensor((groups,), cutlass.Float32)
        acc.fill(cutlass.Float32(-float("inf")))
        full_slots = eligible // cutlass.Int32(32)
        blocks = full_slots // cutlass.Int32(unroll)
        tail = blocks * cutlass.Int32(span) + lane
        last_block = eligible - cutlass.Int32(1)

        if cutlass.const_expr(is_fp16):
            # Packed f16x2 group maxima for every row length: lane ``lane``
            # owns the eight halves of each 16-byte vector it loads, so each
            # (lane, half position) pair is one of 256 disjoint groups and
            # max.f16x2 folds two stored halves per instruction.
            hunroll = cutlass.const_expr(4)
            acc2 = cute.make_rmem_tensor((4,), cutlass.Uint32)
            acc2.fill(cutlass.Uint32(0xFC00FC00))
            hslots = eligible // cutlass.Int32(256)
            hblocks = hslots // cutlass.Int32(hunroll)
            lane_address = _global_address(mScoreRow.iterator) + cutlass.Int64(
                lane * cutlass.Int32(16)
            )
            for hblk in range(hblocks):
                hvecs = [
                    _load_global_v4_b32(
                        lane_address
                        + cutlass.Int64(hblk * cutlass.Int32(hunroll) + u)
                        * cutlass.Int64(512)
                    )
                    for u in range(hunroll)
                ]
                for p in cutlass.range_constexpr(4):
                    m01 = _hmax2(hvecs[0][p], hvecs[1][p])
                    m23 = _hmax2(hvecs[2][p], hvecs[3][p])
                    acc2[p] = _hmax2(acc2[p], _hmax2(m01, m23))
            if hslots > cutlass.Int32(0):
                # Up to hunroll - 1 trailing whole vectors: clamped in-bounds
                # loads stay batched; slots past ``hslots`` fold -inf.
                for u in cutlass.range_constexpr(hunroll - 1):
                    hvslot = hblocks * cutlass.Int32(hunroll) + u
                    hload_slot = hvslot
                    if hload_slot > hslots - cutlass.Int32(1):
                        hload_slot = hslots - cutlass.Int32(1)
                    hwords = _load_global_v4_b32(
                        lane_address + cutlass.Int64(hload_slot) * cutlass.Int64(512)
                    )
                    for p in cutlass.range_constexpr(4):
                        hword = hwords[p]
                        if hvslot >= hslots:
                            hword = cutlass.Uint32(0xFC00FC00)
                        acc2[p] = _hmax2(acc2[p], hword)
            # Scalar remainder below one warp vector span (256 halves): group
            # u = 2p + h takes half h of packed word p, so pairs of stored
            # halves fold into the packed maxima (lanes past the row fold -inf).
            hremainder = hslots * cutlass.Int32(256) + lane
            for p in cutlass.range_constexpr(4):
                hpair = cutlass.Uint32(0)
                for h in cutlass.range_constexpr(2):
                    hblock_id = hremainder + (2 * p + h) * 32
                    hload_id = hblock_id
                    if hload_id > last_block:
                        hload_id = last_block
                    hbits = cutlass.Uint32(_half_as_uint16(mScoreRow[hload_id]))
                    if hblock_id > last_block:
                        hbits = cutlass.Uint32(0xFC00)
                    hpair = hpair | (hbits << cutlass.Uint32(16 * h))
                acc2[p] = _hmax2(acc2[p], hpair)
        else:
            vec = cutlass.const_expr(4)
            vspan = cutlass.const_expr(vec * 32)
            vunroll = cutlass.const_expr(self.vec_unroll)
            vec_slots = eligible // cutlass.Int32(vspan)
            vec_blocks = vec_slots // cutlass.Int32(vunroll)
            if vec_blocks > cutlass.Int32(0):
                # 16-byte vector loads: rows start 16-byte aligned (aligned base,
                # row stride a multiple of 32 scores) and every vector is in bounds.
                row_ptr = mScoreRow.iterator.align(16)
                for blk in range(vec_blocks):
                    for u in cutlass.range_constexpr(vunroll):
                        offset = cute.assume(
                            (blk * cutlass.Int32(vunroll) + u) * cutlass.Int32(vspan)
                            + lane * cutlass.Int32(vec),
                            divby=vec,
                        )
                        rvec = cute.make_rmem_tensor((vec,), mScoreRow.element_type)
                        cute.autovec_copy(
                            cute.make_tensor(
                                row_ptr + offset, cute.make_layout((vec,))
                            ),
                            rvec,
                        )
                        folded = acc[u % groups]
                        for c in cutlass.range_constexpr(vec):
                            folded = cute.arch.fmax(folded, rvec[c].to(cutlass.Float32))
                        acc[u % groups] = folded
                # Tails load unconditionally from clamped in-bounds addresses so the
                # loads stay batched; out-of-range lanes fold -inf, which keeps every
                # group a disjoint set of distinct blocks.
                for u in cutlass.range_constexpr(vunroll):
                    vslot = vec_blocks * cutlass.Int32(vunroll) + u
                    load_slot = vslot
                    if load_slot > vec_slots - cutlass.Int32(1):
                        load_slot = vec_slots - cutlass.Int32(1)
                    offset = cute.assume(
                        load_slot * cutlass.Int32(vspan) + lane * cutlass.Int32(vec),
                        divby=vec,
                    )
                    rvec = cute.make_rmem_tensor((vec,), mScoreRow.element_type)
                    cute.autovec_copy(
                        cute.make_tensor(row_ptr + offset, cute.make_layout((vec,))),
                        rvec,
                    )
                    vmax = rvec[0].to(cutlass.Float32)
                    for c in cutlass.range_constexpr(1, vec):
                        vmax = cute.arch.fmax(vmax, rvec[c].to(cutlass.Float32))
                    if vslot >= vec_slots:
                        vmax = cutlass.Float32(-float("inf"))
                    acc[u % groups] = cute.arch.fmax(acc[u % groups], vmax)
                remainder = vec_slots * cutlass.Int32(vspan) + lane
                for u in cutlass.range_constexpr(vec):
                    block_id = remainder + u * 32
                    load_id = block_id
                    if load_id > last_block:
                        load_id = last_block
                    score = mScoreRow[load_id].to(cutlass.Float32)
                    if block_id > last_block:
                        score = cutlass.Float32(-float("inf"))
                    acc[u % groups] = cute.arch.fmax(acc[u % groups], score)
            else:
                # Short rows: scalar coalesced loads avoid vector-tail overhead.
                for blk in range(blocks):
                    base = blk * cutlass.Int32(span) + lane
                    for u in cutlass.range_constexpr(unroll):
                        score = mScoreRow[base + u * 32].to(cutlass.Float32)
                        acc[u % groups] = cute.arch.fmax(acc[u % groups], score)
                for u in cutlass.range_constexpr(unroll):
                    block_id = tail + u * 32
                    if block_id < eligible:
                        score = mScoreRow[block_id].to(cutlass.Float32)
                        acc[u % groups] = cute.arch.fmax(acc[u % groups], score)

        group_keys = cute.make_rmem_tensor((groups,), cutlass.Uint32)
        lane_max = cutlass.Uint32(0)
        for g in cutlass.range_constexpr(groups):
            key = cutlass.Uint32(0)
            if cutlass.const_expr(is_fp16):
                # Stored-half keys straight from the packed maxima.
                hword = acc2[g // 2]
                if cutlass.const_expr(g % 2 == 1):
                    hword = hword >> cutlass.Uint32(16)
                key = _key16_from_bits(hword & cutlass.Uint32(0xFFFF))
            else:
                key = _ordered_key32(acc[g])
            group_keys[g] = key
            if key > lane_max:
                lane_max = key
        # The lane's 4th largest group key: sort both halves of 4 descending,
        # then the 4th largest of the union is
        # max(a3, b3, min(a2, b0), min(a1, b1), min(a0, b2)).  At least
        # 4 * 32 = 128 disjoint groups reach the warp minimum ``lo`` of these,
        # so ``lo`` <= the 127th largest group key.
        halves = cute.make_rmem_tensor((groups,), cutlass.Uint32)
        for g in cutlass.range_constexpr(groups):
            halves[g] = group_keys[g]
        for h in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(len(_SORT4_NETWORK)):
                ia = h * 4 + _SORT4_NETWORK[k][0]
                ib = h * 4 + _SORT4_NETWORK[k][1]
                a = halves[ia]
                b = halves[ib]
                big = a
                small = b
                if b > a:
                    big = b
                    small = a
                halves[ia] = big
                halves[ib] = small
        fourth = halves[3]
        if halves[7] > fourth:
            fourth = halves[7]
        for k in cutlass.range_constexpr(3):
            pair_min = halves[2 - k]
            if halves[4 + k] < pair_min:
                pair_min = halves[4 + k]
            if pair_min > fourth:
                fourth = pair_min
        lo = cute.arch.warp_redux_sync(fourth, "umin")
        # Upper histogram edge: the smallest lane maximum.  Larger keys share
        # the clamped top bin, whose lower edge never exceeds the keys it holds.
        hi_edge = cute.arch.warp_redux_sync(lane_max, "umin")
        kmax = cute.arch.warp_redux_sync(lane_max, "umax")
        top_bin = cutlass.Int32(self.num_bins - 1)

        # The bin of the 127th largest of the 256 disjoint group maxima: its
        # lower edge has at least 127 distinct eligible blocks at or above it.
        shift = _bin_shift(hi_edge - lo)
        self._clear_hist(sHistRow, lane)
        cute.arch.sync_warp()
        for g in cutlass.range_constexpr(groups):
            gkey = group_keys[g]
            if gkey >= lo:
                # Clamp before the signed conversion: with a zero shift (most
                # lanes hold only sentinels) a key 2**31 above ``lo`` would
                # wrap negative and miss the top-bin clamp.
                gbin = (gkey - lo) >> shift
                if gbin > cutlass.Uint32(self.num_bins - 1):
                    gbin = cutlass.Uint32(self.num_bins - 1)
                _hist_add(sHistRow, cutlass.Int32(gbin))
        cute.arch.sync_warp()
        bound_bin, bound_above, _bound_count = _find_bin(
            sHistRow, cutlass.Int32(self.need), lane
        )
        t_key = lo + (cutlass.Uint32(bound_bin) << shift)
        # A coarse bin can still be a loose bound, and the clamped top bin may
        # reach ``kmax``: refine once inside the threshold bin.
        refine_shift = cutlass.const_expr(4 if is_fp16 else 16)
        if shift > cutlass.Uint32(refine_shift) or bound_bin == top_bin:
            lo2 = t_key
            span2 = (cutlass.Uint32(1) << shift) - cutlass.Uint32(1)
            hi2 = kmax
            if bound_bin != top_bin and kmax - t_key > span2:
                hi2 = t_key + span2
            shift2 = _bin_shift(hi2 - lo2)
            cute.arch.sync_warp()
            self._clear_hist(sHistRow, lane)
            cute.arch.sync_warp()
            for g in cutlass.range_constexpr(groups):
                gkey = group_keys[g]
                if gkey >= lo2 and gkey <= hi2:
                    _hist_add(sHistRow, cutlass.Int32((gkey - lo2) >> shift2))
            cute.arch.sync_warp()
            bin2, _above2, _count2 = _find_bin(
                sHistRow, cutlass.Int32(self.need) - bound_above, lane
            )
            t_key = lo2 + (cutlass.Uint32(bin2) << shift2)
        threshold = cutlass.Float32(0.0)
        if cutlass.const_expr(is_fp16):
            threshold = _key16_to_float(t_key)
        else:
            threshold = _key32_to_float(t_key)

        # ---- 2. filter pass: survivor bitmap of scores >= threshold.
        words = (eligible + cutlass.Int32(31)) // cutlass.Int32(32)
        if cutlass.const_expr(is_fp16):
            # Lane l loads the 8 consecutive halves [256c + 8l, 256c + 8l + 8)
            # of chunk c as one 16-byte vector, compares them packed against
            # the exact FP16 threshold and stores their survivor bits as byte
            # 32c + l: exactly the little-endian bit order of the bitmap words
            # (bit b of word w is block 32w + b).
            thr_bits = (t_key ^ cutlass.Uint32(0xFFFF)) & cutlass.Uint32(0xFFFF)
            if t_key >= cutlass.Uint32(0x8000):
                thr_bits = t_key ^ cutlass.Uint32(0x8000)
            thr2 = thr_bits | (thr_bits << cutlass.Uint32(16))
            sBitmapBytes = cute.make_tensor(
                cute.recast_ptr(sBitmapRow.iterator, dtype=cutlass.Uint8),
                cute.make_layout((self.bitmap_words * 4,)),
            )
            fchunk_unroll = cutlass.const_expr(4)
            row_address = _global_address(mScoreRow.iterator)
            flane_address = row_address + cutlass.Int64(lane * cutlass.Int32(16))
            fchunks = (eligible + cutlass.Int32(255)) // cutlass.Int32(256)
            ffull_groups = (eligible // cutlass.Int32(256)) // cutlass.Int32(
                fchunk_unroll
            )
            # Checked tail group first (the bound pass streamed the row
            # forwards, so the most recently cached lines are re-read first).
            # Its bytes stay inside the bitmap because the tier's chunk count
            # is a multiple of the unroll; only words below ``words`` are read.
            ftail_chunk = ffull_groups * cutlass.Int32(fchunk_unroll)
            if ftail_chunk < fchunks:
                ftail_vecs = []
                for u in cutlass.range_constexpr(fchunk_unroll):
                    fstart = (ftail_chunk + cutlass.Int32(u)) * cutlass.Int32(
                        256
                    ) + lane * cutlass.Int32(8)
                    fload = fstart
                    # Only vectors inside [0, eligible) are loaded.  Lanes past
                    # the row or straddling its end read the row's first
                    # halves instead; the straddling lane reloads its halves
                    # below with clamped scalar loads.
                    if fload + cutlass.Int32(8) > eligible:
                        fload = cutlass.Int32(0)
                    ftail_vecs.append(
                        _load_global_v4_b32(
                            row_address + cutlass.Int64(fload) * cutlass.Int64(2)
                        )
                    )
                for u in cutlass.range_constexpr(fchunk_unroll):
                    fstart = (ftail_chunk + cutlass.Int32(u)) * cutlass.Int32(
                        256
                    ) + lane * cutlass.Int32(8)
                    fkeep = eligible - fstart
                    if fkeep < cutlass.Int32(0):
                        fkeep = cutlass.Int32(0)
                    if fkeep > cutlass.Int32(8):
                        fkeep = cutlass.Int32(8)
                    fwords = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for p in cutlass.range_constexpr(4):
                        fwords[p] = ftail_vecs[u][p]
                    if fkeep > cutlass.Int32(0) and fkeep < cutlass.Int32(8):
                        for p in cutlass.range_constexpr(4):
                            fpair = cutlass.Uint32(0)
                            for h in cutlass.range_constexpr(2):
                                fid = fstart + cutlass.Int32(2 * p + h)
                                if fid > last_block:
                                    fid = last_block
                                fbits = cutlass.Uint32(_half_as_uint16(mScoreRow[fid]))
                                fpair = fpair | (fbits << cutlass.Uint32(16 * h))
                            fwords[p] = fpair
                    fbyte = _hge_byte(fwords[0], fwords[1], fwords[2], fwords[3], thr2)
                    fbyte = fbyte & (
                        (cutlass.Uint32(1) << cutlass.Uint32(fkeep)) - cutlass.Uint32(1)
                    )
                    sBitmapBytes[
                        (ftail_chunk + cutlass.Int32(u)) * cutlass.Int32(32) + lane
                    ] = cutlass.Uint8(fbyte)
            for frgrp in range(ffull_groups):
                fgrp = ffull_groups - cutlass.Int32(1) - frgrp
                fvecs = [
                    _load_global_v4_b32(
                        flane_address
                        + cutlass.Int64(fgrp * cutlass.Int32(fchunk_unroll) + u)
                        * cutlass.Int64(512)
                    )
                    for u in range(fchunk_unroll)
                ]
                for u in cutlass.range_constexpr(fchunk_unroll):
                    fv = fvecs[u]
                    fbyte = _hge_byte(fv[0], fv[1], fv[2], fv[3], thr2)
                    sBitmapBytes[
                        (fgrp * cutlass.Int32(fchunk_unroll) + cutlass.Int32(u))
                        * cutlass.Int32(32)
                        + lane
                    ] = cutlass.Uint8(fbyte)
        else:
            # Lane l loads the 8 consecutive scores [256c + 8l, 256c + 8l + 8)
            # of chunk c as two 16-byte vectors and stores their survivor bits
            # as byte 32c + l (the little-endian bitmap word order).
            sBitmapBytes = cute.make_tensor(
                cute.recast_ptr(sBitmapRow.iterator, dtype=cutlass.Uint8),
                cute.make_layout((self.bitmap_words * 4,)),
            )
            gchunk_unroll = cutlass.const_expr(self.filter_unroll)
            grow_ptr = mScoreRow.iterator.align(16)
            gchunks = (eligible + cutlass.Int32(255)) // cutlass.Int32(256)
            gfull_groups = (eligible // cutlass.Int32(256)) // cutlass.Int32(
                gchunk_unroll
            )
            # Checked tail group first, then full groups backwards (the bound
            # pass streamed the row forwards).  Tail bytes stay inside the
            # bitmap because the tier's chunk count is a multiple of the unroll.
            gtail_chunk = gfull_groups * cutlass.Int32(gchunk_unroll)
            if gtail_chunk < gchunks:
                gtail_vecs = []
                for u in cutlass.range_constexpr(gchunk_unroll):
                    gstart = (gtail_chunk + cutlass.Int32(u)) * cutlass.Int32(
                        256
                    ) + lane * cutlass.Int32(8)
                    gload = gstart
                    # Only vectors inside [0, eligible) are loaded.  Lanes past
                    # the row or straddling its end read the row's first
                    # scores instead; the straddling lane reloads its scores
                    # below with clamped scalar loads.
                    if gload + cutlass.Int32(8) > eligible:
                        gload = cutlass.Int32(0)
                    for h in cutlass.range_constexpr(2):
                        gvec = cute.make_rmem_tensor((4,), mScoreRow.element_type)
                        goff = cute.assume(gload + cutlass.Int32(h * 4), divby=4)
                        cute.autovec_copy(
                            cute.make_tensor(grow_ptr + goff, cute.make_layout((4,))),
                            gvec,
                        )
                        gtail_vecs.append(gvec)
                for u in cutlass.range_constexpr(gchunk_unroll):
                    gstart = (gtail_chunk + cutlass.Int32(u)) * cutlass.Int32(
                        256
                    ) + lane * cutlass.Int32(8)
                    gkeep = eligible - gstart
                    if gkeep < cutlass.Int32(0):
                        gkeep = cutlass.Int32(0)
                    if gkeep > cutlass.Int32(8):
                        gkeep = cutlass.Int32(8)
                    ga = gtail_vecs[2 * u]
                    gb = gtail_vecs[2 * u + 1]
                    if gkeep > cutlass.Int32(0) and gkeep < cutlass.Int32(8):
                        for c in cutlass.range_constexpr(8):
                            gid = gstart + cutlass.Int32(c)
                            if gid > last_block:
                                gid = last_block
                            if cutlass.const_expr(c < 4):
                                ga[c] = mScoreRow[gid]
                            else:
                                gb[c - 4] = mScoreRow[gid]
                    gbyte = _fge_byte(
                        ga[0].to(cutlass.Float32),
                        ga[1].to(cutlass.Float32),
                        ga[2].to(cutlass.Float32),
                        ga[3].to(cutlass.Float32),
                        gb[0].to(cutlass.Float32),
                        gb[1].to(cutlass.Float32),
                        gb[2].to(cutlass.Float32),
                        gb[3].to(cutlass.Float32),
                        threshold,
                    )
                    gbyte = gbyte & (
                        (cutlass.Uint32(1) << cutlass.Uint32(gkeep)) - cutlass.Uint32(1)
                    )
                    sBitmapBytes[
                        (gtail_chunk + cutlass.Int32(u)) * cutlass.Int32(32) + lane
                    ] = cutlass.Uint8(gbyte)
            for grgrp in range(gfull_groups):
                ggrp = gfull_groups - cutlass.Int32(1) - grgrp
                gvecs = []
                for u in cutlass.range_constexpr(gchunk_unroll):
                    for h in cutlass.range_constexpr(2):
                        gvec = cute.make_rmem_tensor((4,), mScoreRow.element_type)
                        goff = cute.assume(
                            (ggrp * cutlass.Int32(gchunk_unroll) + cutlass.Int32(u))
                            * cutlass.Int32(256)
                            + lane * cutlass.Int32(8)
                            + cutlass.Int32(h * 4),
                            divby=4,
                        )
                        cute.autovec_copy(
                            cute.make_tensor(grow_ptr + goff, cute.make_layout((4,))),
                            gvec,
                        )
                        gvecs.append(gvec)
                for u in cutlass.range_constexpr(gchunk_unroll):
                    ga = gvecs[2 * u]
                    gb = gvecs[2 * u + 1]
                    gbyte = _fge_byte(
                        ga[0].to(cutlass.Float32),
                        ga[1].to(cutlass.Float32),
                        ga[2].to(cutlass.Float32),
                        ga[3].to(cutlass.Float32),
                        gb[0].to(cutlass.Float32),
                        gb[1].to(cutlass.Float32),
                        gb[2].to(cutlass.Float32),
                        gb[3].to(cutlass.Float32),
                        threshold,
                    )
                    sBitmapBytes[
                        (ggrp * cutlass.Int32(gchunk_unroll) + cutlass.Int32(u))
                        * cutlass.Int32(32)
                        + lane
                    ] = cutlass.Uint8(gbyte)
        cute.arch.sync_warp()

        # The full-row passes are complete: hint the row this warp's successor
        # one resident wave later takes, keeping about one row per warp in
        # L2.  That row sees ``wave_rows`` fewer tokens, so
        # ``eligible - wave_rows // block_size`` exceeds its eligible blocks by
        # at most one block, which is still inside that row.
        if has_next and lane == cutlass.Int32(0):
            next_eligible = eligible - wave_rows // cutlass.Int32(self.block_size)
            next_bytes = (next_eligible * cutlass.Int32(elem_bytes)) & cutlass.Int32(
                -16
            )
            if next_bytes > cutlass.Int32(batch_bytes):
                if cutlass.Int64(next_bytes) * cutlass.Int64(wave_rows) * cutlass.Int64(
                    2
                ) <= cutlass.Int64(self.l2_bytes):
                    _prefetch_l2_bulk(
                        _global_address(
                            mTopkScore[(q_global - wave_rows, None)].iterator
                        ),
                        next_bytes,
                    )

        # ---- 3. ordered survivor compaction.
        rounds = (words + cutlass.Int32(31)) // cutlass.Int32(32)
        survivors = cutlass.Int32(0)
        for r in range(rounds):
            word = r * cutlass.Int32(32) + lane
            bits = cutlass.Uint32(0)
            if word < words:
                bits = cutlass.Uint32(sBitmapRow[word])
            count = cutlass.Int32(cute.arch.popc(bits))
            inclusive = _warp_scan_inclusive(count, lane, 32)
            pos = survivors + inclusive - count
            survivors = survivors + cute.arch.shuffle_sync(inclusive, 31)
            while bits != cutlass.Uint32(0):
                lowest = bits & (cutlass.Uint32(0) - bits)
                bit_idx = cutlass.Int32(cute.arch.bfind(lowest))
                if pos < cutlass.Int32(capacity):
                    sIdxRow[pos] = cutlass.Uint16(word * cutlass.Int32(32) + bit_idx)
                pos = pos + cutlass.Int32(1)
                bits = bits ^ lowest
        cute.arch.sync_warp()

        if survivors <= cutlass.Int32(capacity):
            last_pos = survivors - cutlass.Int32(1)
            # The gather builds round 0 of the threshold descent: every
            # survivor key lies in [t_key, kmax], binned at the shift the
            # descent would choose for that range.
            shift0 = cutlass.Uint32(0)
            if cutlass.const_expr(not is_fp16):
                shift0 = _bin_shift(kmax - t_key)
            self._clear_hist(sHistRow, lane)
            cute.arch.sync_warp()
            # One batch of clamped loads per lane covers the whole survivor
            # list (at most 256): six warp spans up to 192 survivors, eight
            # otherwise.  The branch is warp-uniform.
            if survivors > cutlass.Int32(192):
                self._gather_bin_keys(
                    8,
                    last_pos,
                    t_key,
                    shift0,
                    mScoreRow,
                    sKeysRow,
                    sIdxRow,
                    sHistRow,
                    lane,
                )
            else:
                self._gather_bin_keys(
                    6,
                    last_pos,
                    t_key,
                    shift0,
                    mScoreRow,
                    sKeysRow,
                    sIdxRow,
                    sHistRow,
                    lane,
                )
            cute.arch.sync_warp()
            self._resolve_and_store(
                True,
                survivors,
                t_key,
                kmax,
                mScoreRow,
                sKeysRow,
                sIdxRow,
                sHistRow,
                mTopkIdx,
                mTopkLength,
                q_global,
                eligible,
                lane,
                True,
            )
        else:
            self._resolve_and_store(
                False,
                eligible,
                t_key,
                kmax,
                mScoreRow,
                sKeysRow,
                sIdxRow,
                sHistRow,
                mTopkIdx,
                mTopkLength,
                q_global,
                eligible,
                lane,
            )

    @cute.jit
    def launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        grid = (cute.ceil_div(max_seqlen_q, self.row_warps), batch, 1)
        # Rows of one resident wave per batch: assuming CTAs start in index
        # order as resident ones retire, the CTA one wave later takes the rows
        # ``wave_rows`` further along the longest-first order.
        resident_rows = cutlass.Int32(
            self.sm_count * self.prefetch_ctas_per_sm * self.row_warps
        )
        wave_rows = resident_rows // batch
        # Rows resident at once: the whole launch when it is below one wave.
        inflight_rows = max_seqlen_q * batch
        if inflight_rows > resident_rows:
            inflight_rows = resident_rows
        self.warp_kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
            wave_rows,
            inflight_rows,
        ).launch(
            grid=grid,
            block=(self.row_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def warp_kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
        wave_rows: cutlass.Int32,
        inflight_rows: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        task_idx, batch_idx, _ = cute.arch.block_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        row_warps = cutlass.const_expr(self.row_warps)
        capacity = cutlass.const_expr(self.list_capacity)

        smem = SmemAllocator()
        sBitmap = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout(
                (row_warps, self.bitmap_words), stride=(self.bitmap_words, 1)
            ),
            byte_alignment=128,
        )
        sHist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (row_warps, self.num_bins), stride=(self.num_bins, 1)
            ),
            byte_alignment=128,
        )
        sKeys = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((row_warps, capacity), stride=(capacity, 1)),
            byte_alignment=128,
        )
        sIdx = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout((row_warps, capacity), stride=(capacity, 1)),
            byte_alignment=128,
        )

        q_start, seq_q, seq_k = _request_rows(
            mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
        )
        # Longest (latest) rows first: causal rows grow with the query index.
        order = task_idx * cutlass.Int32(row_warps) + warp
        q_local = max_seqlen_q - cutlass.Int32(1) - order
        row_valid = q_local >= cutlass.Int32(0) and q_local < seq_q
        visible_blocks = _row_visible_blocks(
            mRowVisibleBlocks, q_start, seq_q, seq_k, q_local, self.block_size
        )
        if cutlass.const_expr(self.skip_from_blocks > 0):
            if cutlass.const_expr(mRowVisibleBlocks is None):
                raise ValueError("skip_from_blocks needs a row-table launch")
            # Short rows only, and only while the sampled row table holds a
            # majority of them (else the radix grid selects every row). Every
            # warp evaluates the sample (full-warp ballots, no divergence).
            short_majority = _short_row_majority(
                mRowVisibleBlocks, max_seqlen_q, lane
            )
            row_valid = row_valid and visible_blocks < cutlass.Int32(
                self.skip_from_blocks
            )
            row_valid = row_valid and short_majority
        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(self.skip_from_blocks > 0):
                # The radix grid that follows reads only the plan's row table
                # before its own wait for this whole grid: it may launch and
                # set up while this grid waits for the score GEMM.
                cute.arch.griddepcontrol_launch_dependents()
                # A CTA none of whose warps selects a row (every one of its
                # rows is long, or the radix grid takes the whole launch)
                # reads no score and exits without waiting for the score GEMM,
                # so the radix CTAs find its slot free. CTA 0 still waits: this
                # grid never completes ahead of the score GEMM, and the radix
                # grid's wait for it keeps covering the scores.
                # Lane w < row_warps resolves warp w's row from the plan's row
                # table only, as above.
                peer_order = task_idx * cutlass.Int32(row_warps) + lane
                peer_local = max_seqlen_q - cutlass.Int32(1) - peer_order
                peer_blocks = _row_visible_blocks(
                    mRowVisibleBlocks, q_start, seq_q, seq_k, peer_local, self.block_size
                )
                peer_valid = (
                    lane < cutlass.Int32(row_warps)
                    and peer_local >= cutlass.Int32(0)
                    and peer_local < seq_q
                    and peer_blocks < cutlass.Int32(self.skip_from_blocks)
                )
                cta_rows = cutlass.Uint32(
                    cute.arch.vote_ballot_sync(peer_valid)
                ) != cutlass.Uint32(0)
                if (cta_rows and short_majority) or task_idx + batch_idx == cutlass.Int32(0):
                    cute.arch.griddepcontrol_wait()
            else:
                cute.arch.griddepcontrol_wait()
                # Every consumer of the TopK waits for this grid before reading
                # it, so it may launch and set up now.
                cute.arch.griddepcontrol_launch_dependents()
        if row_valid:
            q_global = q_start + q_local
            if visible_blocks > cutlass.Int32(self.topk):
                self._select_row(
                    mTopkScore[(q_global, None)],
                    mTopkIdx,
                    mTopkLength,
                    q_global,
                    visible_blocks - cutlass.Int32(1),
                    sBitmap[(warp, None)],
                    sHist[(warp, None)],
                    sKeys[(warp, None)],
                    sIdx[(warp, None)],
                    lane,
                    mTopkScore,
                    wave_rows,
                    inflight_rows,
                    order < wave_rows,
                    q_local >= wave_rows and q_local - wave_rows < seq_q,
                )
            else:
                # Rows of at most TopK visible blocks take every block.
                _store_short_row(
                    mTopkIdx, mTopkLength, q_global, visible_blocks, lane, self.topk
                )


@dataclass(frozen=True)
class _DeviceLimits:
    """Occupancy and cache capacities of the selector's target device."""

    sm_count: int
    max_threads_per_sm: int
    max_smem_per_sm: int
    max_regs_per_sm: int
    max_smem_per_cta: int
    max_ctas_per_sm: int
    l2_bytes: int
    # SM103 (compute capability 10.3+): its 65536-block FP32 dispatch differs
    # from SM100's.
    native_sm103: bool = False


def _target_cuda_device():
    """Return the CUDA device the selector is constructed for.

    Callers construct (and compile) the selector under the device that owns
    the score tensor, e.g. ``torch.cuda.device(scores.device)``.  The device of
    the current context is used when one exists; otherwise the runtime's
    selected device, which needs no current context.
    """

    result, device = cuda.cuCtxGetDevice()
    if result == cuda.CUresult.CUDA_SUCCESS:
        return device
    (result,) = cuda.cuInit(0)
    if result != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError("TopK could not initialize the CUDA driver")
    result, ordinal = cuda_runtime.cudaGetDevice()
    if result != cuda_runtime.cudaError_t.cudaSuccess:
        raise RuntimeError("TopK could not resolve the selected CUDA device")
    result, device = cuda.cuDeviceGet(ordinal)
    if result != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError("TopK could not resolve the selected CUDA device")
    return device


def _query_device_limits() -> _DeviceLimits:
    """Query the target device's capacities once, before tracing starts.

    The values are compile-time constants of the generated code.  On the
    supported SM100/SM103 parts they are fixed by the compute capability and
    the SM count, which the indexer interfaces include in their compile keys.
    """

    device = _target_cuda_device()
    attribute = cuda.CUdevice_attribute

    def query(name, what: str) -> int:
        result, value = cuda.cuDeviceGetAttribute(name, device)
        if result != cuda.CUresult.CUDA_SUCCESS or int(value) <= 0:
            raise RuntimeError(f"TopK could not resolve {what}")
        return int(value)

    # The compute capability, read as the score GEMMs read it: SM103 is
    # ``cc_major == 10 and cc_minor >= 3``.
    result, cc_major = cuda.cuDeviceGetAttribute(
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device
    )
    result_minor, cc_minor = cuda.cuDeviceGetAttribute(
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device
    )
    if (
        result != cuda.CUresult.CUDA_SUCCESS
        or result_minor != cuda.CUresult.CUDA_SUCCESS
    ):
        raise RuntimeError("TopK could not resolve the compute capability")

    return _DeviceLimits(
        sm_count=query(attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, "SM count"),
        max_threads_per_sm=query(
            attribute.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
            "SM thread capacity",
        ),
        max_smem_per_sm=query(
            attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            "SM shared-memory capacity",
        ),
        max_regs_per_sm=query(
            attribute.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
            "SM register capacity",
        ),
        max_smem_per_cta=query(
            attribute.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            "CTA shared-memory capacity",
        ),
        max_ctas_per_sm=query(
            attribute.CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
            "SM CTA capacity",
        ),
        l2_bytes=query(attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, "L2 capacity"),
        native_sm103=int(cc_major) == 10 and int(cc_minor) >= 3,
    )


@cutlass.dsl_user_op
def _smem_u32_addr(pointer, *, loc=None, ip=None) -> cutlass.Int32:
    """Return the 32-bit shared-window address of a shared-memory pointer."""

    return cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )


@cutlass.dsl_user_op
def _bulk_load_row(
    dst: cutlass.Int32,
    src: cutlass.Int64,
    nbytes: cutlass.Int32,
    mbar: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """One flat bulk copy global -> shared completing on an mbarrier."""

    llvm.inline_asm(
        None,
        [
            dst.ir_value(loc=loc, ip=ip),
            src.ir_value(loc=loc, ip=ip),
            nbytes.ir_value(loc=loc, ip=ip),
            mbar.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _BulkRowSelector:
    """One query row per warp, the row staged in shared memory by one bulk copy.

    Each single-warp CTA owns a shared-memory slot sized from the public row
    stride of the score tensor.  Lane 0 stages a row's eligible prefix with a
    single ``cp.async.bulk`` completing on an mbarrier (the sub-16-byte tail is
    filled by lane loads), so every score is read from global memory once and
    no registers are held for loads in flight.  The selection then reads the
    staged copy:

    1. bound: float maxima of 256 disjoint groups; the 127th largest group
       maximum (an adaptive-histogram bin edge) is a guaranteed lower bound of
       the exact 127th score,
    2. filter: one ballot per 32 scores, compacted in ascending block order
       into a survivor list,
    3. exact keys of the survivors are gathered into a log-binned histogram
       above the bound; a split threshold bin of at most one warp of members
       is ranked pairwise by (key desc, block id asc), larger ones descend
       radix-wise, and an ordered ballot emit writes the winners.

    Survivor sets above ``list_capacity`` resolve by an exact descent over the
    whole staged row.  When a CTA owns several rows, the next row's bulk copy
    is issued once the staged scores are no longer read, overlapping its
    global latency with the current row's resolution.
    """

    def __init__(
        self,
        *,
        topk: int,
        block_size: int,
        max_kv_blocks: int,
        use_pdl: bool,
        sm_count: int,
        max_smem_per_sm: int,
        max_smem_per_cta: int,
        max_ctas_per_sm: int,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.need = topk - init_blocks - local_blocks
        self.block_size = block_size
        self.use_pdl = use_pdl
        self.sm_count = sm_count
        self.max_smem_per_sm = max_smem_per_sm
        self.max_ctas_per_sm = max_ctas_per_sm
        # Compacted survivor capacity; larger survivor sets resolve exactly
        # over the staged row instead.
        self.list_capacity = 256
        # Histogram bins (8 per lane).
        self.num_bins = 256
        # Rows owned by one CTA at most; the launch picks fewer when the grid
        # would otherwise under-fill the device.
        self.max_rows_per_cta = 4
        # Slot granularity in scores: whole 8-word filter batches and whole
        # 512-byte bound-pass chunks stay inside the slot.
        self.slot_granule = 256
        # Static shared-memory layout (mirrors the allocation order below).
        offset = 0
        for size, alignment in (
            (8, 128),  # mbarrier
            (self.num_bins * 4, 128),  # histogram
            (self.list_capacity * 4, 128),  # survivor keys
            (self.list_capacity * 2, 128),  # survivor block ids
            (32 * 4, 128),  # threshold-bin member keys
            (32 * 4, 128),  # threshold-bin member ids
        ):
            offset = (offset + alignment - 1) // alignment * alignment
            offset += size
        self.slot_offset = (offset + 127) // 128 * 128
        # Scores of the largest slot: a row's staged prefix stays below the
        # tier's blocks whatever the launch's score-row stride is.
        self.max_slot_elems = (
            (max_kv_blocks + self.slot_granule - 1)
            // self.slot_granule
            * self.slot_granule
        )
        if self.slot_offset + self.max_slot_elems * 4 > max_smem_per_cta:
            raise ValueError(
                "TopK bulk selector slot exceeds the CTA shared-memory limit"
            )

    # ------------------------------------------------------------ helpers
    @cute.jit
    def _key_of(self, sRow: cute.Tensor, pos: cutlass.Int32) -> cutlass.Uint32:
        """Exact order key of the staged score at ``pos``."""

        if cutlass.const_expr(sRow.element_type == cutlass.Float16):
            return _ordered_key16(sRow[pos])
        return _ordered_key32(sRow[pos])

    @cute.jit
    def _log_bin(self, x: cutlass.Uint32) -> cutlass.Int32:
        """Monotone bin of ``x``: exact below 16, then 8 bins per octave (<= 239)."""

        top = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(x))
        shift = top - cutlass.Int32(3)
        if shift < cutlass.Int32(0):
            shift = cutlass.Int32(0)
        octave = top - cutlass.Int32(2)
        if octave < cutlass.Int32(0):
            octave = cutlass.Int32(0)
        return octave * cutlass.Int32(8) + cutlass.Int32(
            (x >> cutlass.Uint32(shift)) & cutlass.Uint32(7)
        )

    @cute.jit
    def _log_bin_lo(self, b: cutlass.Int32) -> cutlass.Uint32:
        """Smallest ``x`` with ``_log_bin(x) == b`` (``b <= 239``)."""

        lo = cutlass.Uint32(b)
        if b >= cutlass.Int32(16):
            lo = (
                cutlass.Uint32(8) + cutlass.Uint32(b & cutlass.Int32(7))
            ) << cutlass.Uint32((b >> cutlass.Int32(3)) - cutlass.Int32(1))
        return lo

    @cute.jit
    def _clear_hist(self, sHist: cute.Tensor, lane: cutlass.Int32):
        for i in cutlass.range_constexpr(self.num_bins // 32):
            sHist[i * 32 + lane] = cutlass.Int32(0)

    @cute.jit
    def _key_at(
        self,
        from_list: cutlass.Constexpr[bool],
        pos: cutlass.Int32,
        sKeys: cute.Tensor,
        sRow: cute.Tensor,
    ) -> cutlass.Uint32:
        if cutlass.const_expr(from_list):
            return cutlass.Uint32(sKeys[pos])
        return self._key_of(sRow, pos)

    @cute.jit
    def _resolve_and_store(
        self,
        from_list: cutlass.Constexpr[bool],
        count: cutlass.Int32,
        lo: cutlass.Uint32,
        hi: cutlass.Uint32,
        sRow: cute.Tensor,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        sHist: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """Exact threshold descent over keys in ``[lo, hi]`` then ordered emit."""

        need = cutlass.Int32(self.need)
        above = cutlass.Int32(0)
        vstar = cutlass.Uint32(0)
        ties = cutlass.Int32(0)
        done = cutlass.Int32(0)
        # Each round either finishes or narrows the key range below
        # 2**shift with shift <= 24, 16, 8: four rounds always suffice.
        for _round in cutlass.range_constexpr(4):
            if done == cutlass.Int32(0):
                key_range = hi - lo
                if key_range == cutlass.Uint32(0):
                    vstar = lo
                    ties = need - above
                    done = cutlass.Int32(1)
                else:
                    shift = _bin_shift(key_range)
                    self._clear_hist(sHist, lane)
                    cute.arch.sync_warp()
                    for pos in range(lane, count, 32):
                        key = self._key_at(from_list, pos, sKeys, sRow)
                        if key >= lo and key <= hi:
                            _hist_add(sHist, cutlass.Int32((key - lo) >> shift))
                    cute.arch.sync_warp()
                    found_bin, found_above, found_count = _find_bin(
                        sHist, need - above, lane
                    )
                    cute.arch.sync_warp()
                    bin_lo = lo + (cutlass.Uint32(found_bin) << shift)
                    above = above + found_above
                    if shift == cutlass.Uint32(0):
                        vstar = bin_lo
                        ties = need - above
                        done = cutlass.Int32(1)
                    elif above + found_count == need:
                        # The whole threshold bin is selected: no tie cut.
                        vstar = bin_lo - cutlass.Uint32(1)
                        ties = cutlass.Int32(0)
                        done = cutlass.Int32(1)
                    else:
                        # Keys above ``hi`` are already counted in ``above``;
                        # the saturating form never wraps past 0xFFFFFFFF.
                        bin_span = (cutlass.Uint32(1) << shift) - cutlass.Uint32(1)
                        bin_hi = hi
                        if hi - bin_lo > bin_span:
                            bin_hi = bin_lo + bin_span
                        min_key = cutlass.Uint32(0xFFFFFFFF)
                        max_key = cutlass.Uint32(0)
                        for pos in range(lane, count, 32):
                            key = self._key_at(from_list, pos, sKeys, sRow)
                            if key >= bin_lo and key <= bin_hi:
                                if key < min_key:
                                    min_key = key
                                if key > max_key:
                                    max_key = key
                        lo = cute.arch.warp_redux_sync(min_key, "umin")
                        hi = cute.arch.warp_redux_sync(max_key, "umax")

        # Ordered emit: positions ascend with block id.
        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        eq_seen = cutlass.Int32(0)
        # Winners fill the slots after the forced init blocks.
        out_pos = cutlass.Int32(self.init_blocks)
        for base in range(0, count, 32):
            pos = base + lane
            valid = pos < count
            key = cutlass.Uint32(0)
            if valid:
                key = self._key_at(from_list, pos, sKeys, sRow)
            is_gt = valid and key > vstar
            is_eq = valid and key == vstar
            eq_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_eq))
            rank = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits & lt_mask))
            win = is_gt or (is_eq and rank < ties)
            win_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(win))
            slot = out_pos + cutlass.Int32(cute.arch.popc(win_bits & lt_mask))
            if win:
                mTopkIdx[(q_global, slot)] = _idx_at(from_list, pos, sIdx)
            eq_seen = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits))
            out_pos = out_pos + cutlass.Int32(cute.arch.popc(win_bits))
        if lane == cutlass.Int32(0):
            mTopkIdx[(q_global, self.topk - 1)] = eligible
            mTopkLength[q_global] = cutlass.Int32(self.topk)
        if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
            _store_forced_row(
                mTopkIdx[(q_global, None)], eligible, lane,
                self.topk, self.init_blocks, self.local_blocks,
            )

    # --------------------------------------------------------------- staging
    @cute.jit
    def _issue_row(
        self,
        mTopkScore: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        slot_addr: cutlass.Int32,
        mbar_ptr,
        lane: cutlass.Int32,
    ):
        """Lane 0 stages the 16-byte-granular prefix of ``[0, eligible)``."""

        vec = cutlass.const_expr(8 if mTopkScore.element_type == cutlass.Float16 else 4)
        esz = cutlass.const_expr(2 if mTopkScore.element_type == cutlass.Float16 else 4)
        if lane == cutlass.Int32(0):
            bulk_elems = eligible & cutlass.Int32(-vec)
            nbytes = bulk_elems * cutlass.Int32(esz)
            # Order this warp's earlier generic reads of the slot before the
            # async-proxy writes that reuse it.
            cute.arch.fence_proxy("async.shared", space="cta")
            if nbytes > cutlass.Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(mbar_ptr, nbytes)
                src = cutlass.Int64(
                    llvm.ptrtoint(
                        cutlass.Int64.mlir_type,
                        mTopkScore[(q_global, None)].iterator.llvm_ptr,
                    )
                )
                _bulk_load_row(slot_addr, src, nbytes, _smem_u32_addr(mbar_ptr))
            else:
                cute.arch.mbarrier_arrive(mbar_ptr)

    @cute.jit
    def _stage_tail(
        self,
        mTopkScore: cute.Tensor,
        sRow: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """Lanes copy the sub-vector tail ``[bulk_elems, eligible)`` and fill
        the slot padding up to the next 256-score granule with -inf, so every
        staged score the vectorized passes read is initialized.  The bulk copy
        writes only ``[0, bulk_elems)``, so these stores never overlap it."""

        vec = cutlass.const_expr(8 if mTopkScore.element_type == cutlass.Float16 else 4)
        granule = cutlass.const_expr(self.slot_granule)
        bulk_elems = eligible & cutlass.Int32(-vec)
        block_id = bulk_elems + lane
        if block_id < eligible:
            sRow[block_id] = mTopkScore[(q_global, block_id)]
        padded = (eligible + cutlass.Int32(granule - 1)) & cutlass.Int32(-granule)
        neg_inf = sRow.element_type(-float("inf"))
        for i in cutlass.range_constexpr(granule // 32):
            pad_id = eligible + cutlass.Int32(32 * i) + lane
            if pad_id < padded:
                sRow[pad_id] = neg_inf

    # ------------------------------------------------------------ bound pass
    @cute.jit
    def _group_keys_fp32(
        self,
        sRow: cute.Tensor,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        group_keys: cute.Tensor,
    ):
        """Keys of 256 disjoint group maxima (8 per lane) over ``[0, eligible)``."""

        neg_inf = cutlass.Float32(-float("inf"))
        acc = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc.fill(neg_inf)
        row_ptr = sRow.iterator
        chunks = eligible // cutlass.Int32(128)
        blocks = chunks // cutlass.Int32(8)
        for blk in range(blocks):
            for u in cutlass.range_constexpr(8):
                offset = cute.assume(
                    (blk * cutlass.Int32(8) + u) * cutlass.Int32(128)
                    + lane * cutlass.Int32(4),
                    divby=4,
                )
                rv = cute.make_rmem_tensor((4,), cutlass.Float32)
                cute.autovec_copy(
                    cute.make_tensor(row_ptr + offset, cute.make_layout((4,))), rv
                )
                acc[u] = _fmax3(_fmax3(acc[u], rv[0], rv[1]), rv[2], rv[3])
        for u in cutlass.range_constexpr(8):
            chunk = blocks * cutlass.Int32(8) + u
            if chunk < chunks:
                offset = cute.assume(
                    chunk * cutlass.Int32(128) + lane * cutlass.Int32(4), divby=4
                )
                rv = cute.make_rmem_tensor((4,), cutlass.Float32)
                cute.autovec_copy(
                    cute.make_tensor(row_ptr + offset, cute.make_layout((4,))), rv
                )
                acc[u] = _fmax3(_fmax3(acc[u], rv[0], rv[1]), rv[2], rv[3])
        tail_base = chunks * cutlass.Int32(128)
        if tail_base < eligible:
            # The partial chunk stays inside the slot (a multiple of
            # ``slot_granule`` scores); scores at or beyond ``eligible`` fold
            # as -inf.
            offset = cute.assume(tail_base + lane * cutlass.Int32(4), divby=4)
            rv = cute.make_rmem_tensor((4,), cutlass.Float32)
            cute.autovec_copy(
                cute.make_tensor(row_ptr + offset, cute.make_layout((4,))), rv
            )
            first = tail_base + lane * cutlass.Int32(4)
            folded = acc[0]
            for c in cutlass.range_constexpr(4):
                value = rv[c]
                if first + c >= eligible:
                    value = neg_inf
                folded = cute.arch.fmax(folded, value)
            acc[0] = folded
        for g in cutlass.range_constexpr(8):
            group_keys[g] = _ordered_key32(acc[g])

    @cute.jit
    def _group_keys_fp16(
        self,
        sRow: cute.Tensor,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        group_keys: cute.Tensor,
    ):
        """Keys of 256 disjoint FP16 group maxima (8 per lane), packed max."""

        neg_inf2 = cutlass.Uint32(0xFC00FC00)
        acc = cute.make_rmem_tensor((4,), cutlass.Uint32)
        acc.fill(neg_inf2)
        word_ptr = cute.recast_ptr(sRow.iterator, dtype=cutlass.Uint32)
        chunks = eligible // cutlass.Int32(256)
        blocks = chunks // cutlass.Int32(4)
        for blk in range(blocks):
            for u in cutlass.range_constexpr(4):
                offset = cute.assume(
                    (blk * cutlass.Int32(4) + u) * cutlass.Int32(128)
                    + lane * cutlass.Int32(4),
                    divby=4,
                )
                rv = cute.make_rmem_tensor((4,), cutlass.Uint32)
                cute.autovec_copy(
                    cute.make_tensor(word_ptr + offset, cute.make_layout((4,))), rv
                )
                acc[u] = _hmax2(
                    acc[u], _hmax2(_hmax2(rv[0], rv[1]), _hmax2(rv[2], rv[3]))
                )
        for u in cutlass.range_constexpr(4):
            chunk = blocks * cutlass.Int32(4) + u
            if chunk < chunks:
                offset = cute.assume(
                    chunk * cutlass.Int32(128) + lane * cutlass.Int32(4), divby=4
                )
                rv = cute.make_rmem_tensor((4,), cutlass.Uint32)
                cute.autovec_copy(
                    cute.make_tensor(word_ptr + offset, cute.make_layout((4,))), rv
                )
                acc[u] = _hmax2(
                    acc[u], _hmax2(_hmax2(rv[0], rv[1]), _hmax2(rv[2], rv[3]))
                )
        tail_base = chunks * cutlass.Int32(256)
        if tail_base < eligible:
            # Halves at or beyond ``eligible`` are replaced by -inf.
            offset = cute.assume(
                chunks * cutlass.Int32(128) + lane * cutlass.Int32(4), divby=4
            )
            rv = cute.make_rmem_tensor((4,), cutlass.Uint32)
            cute.autovec_copy(
                cute.make_tensor(word_ptr + offset, cute.make_layout((4,))), rv
            )
            first = tail_base + lane * cutlass.Int32(8)
            folded = acc[0]
            for c in cutlass.range_constexpr(4):
                word = rv[c]
                if first + cutlass.Int32(2 * c) >= eligible:
                    word = (word & cutlass.Uint32(0xFFFF0000)) | cutlass.Uint32(0xFC00)
                if first + cutlass.Int32(2 * c + 1) >= eligible:
                    word = (word & cutlass.Uint32(0x0000FFFF)) | cutlass.Uint32(
                        0xFC000000
                    )
                folded = _hmax2(folded, word)
            acc[0] = folded
        for g in cutlass.range_constexpr(4):
            group_keys[2 * g] = _key16_from_bits(acc[g] & cutlass.Uint32(0xFFFF))
            group_keys[2 * g + 1] = _key16_from_bits(acc[g] >> cutlass.Uint32(16))

    @cute.jit
    def _lower_bound_key(
        self,
        is_fp16: cutlass.Constexpr[bool],
        group_keys: cute.Tensor,
        sHist: cute.Tensor,
        lane: cutlass.Int32,
    ):
        """(t_key, kmax): a key with at least 127 distinct blocks at or above."""

        kmin = cutlass.Uint32(0xFFFFFFFF)
        kmax = cutlass.Uint32(0)
        for g in cutlass.range_constexpr(8):
            key = group_keys[g]
            if key < kmin:
                kmin = key
            if key > kmax:
                kmax = key
        kmin = cute.arch.warp_redux_sync(kmin, "umin")
        kmax = cute.arch.warp_redux_sync(kmax, "umax")

        # The bin of the 127th largest of the 256 disjoint group maxima: its
        # lower edge has at least 127 distinct eligible blocks at or above it.
        shift = _bin_shift(kmax - kmin)
        self._clear_hist(sHist, lane)
        cute.arch.sync_warp()
        for g in cutlass.range_constexpr(8):
            _hist_add(sHist, cutlass.Int32((group_keys[g] - kmin) >> shift))
        cute.arch.sync_warp()
        bound_bin, bound_above, _bound_count = _find_bin(
            sHist, cutlass.Int32(self.need), lane
        )
        t_key = kmin + (cutlass.Uint32(bound_bin) << shift)
        # Outlying group maxima can stretch the range so far that one bin is
        # a loose bound; refine once inside the threshold bin.
        refine_shift = cutlass.const_expr(4 if is_fp16 else 16)
        if shift > cutlass.Uint32(refine_shift):
            lo2 = t_key
            hi2 = t_key + ((cutlass.Uint32(1) << shift) - cutlass.Uint32(1))
            if hi2 > kmax:
                hi2 = kmax
            shift2 = _bin_shift(hi2 - lo2)
            cute.arch.sync_warp()
            self._clear_hist(sHist, lane)
            cute.arch.sync_warp()
            for g in cutlass.range_constexpr(8):
                gkey = group_keys[g]
                if gkey >= lo2 and gkey <= hi2:
                    _hist_add(sHist, cutlass.Int32((gkey - lo2) >> shift2))
            cute.arch.sync_warp()
            bin2, _above2, _count2 = _find_bin(
                sHist, cutlass.Int32(self.need) - bound_above, lane
            )
            t_key = lo2 + (cutlass.Uint32(bin2) << shift2)
        cute.arch.sync_warp()
        return t_key, kmax

    # ----------------------------------------------------------- filter pass
    @cute.jit
    def _filter_compact(
        self,
        sRow: cute.Tensor,
        sIdx: cute.Tensor,
        threshold: cutlass.Float32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
    ) -> cutlass.Int32:
        """Survivor ids (``score >= threshold``) in ascending order; returns count.

        A round covers 32 ballot words (1024 scores) and lane ``l`` owns word
        ``l``.  Each 8-word batch issues its staged loads back to back, then a
        register select tree routes the warp-uniform ballots to their owner
        lanes.  Words past ``eligible`` (inside the padded slot) are masked by
        their owner lane.  Survivors are written from each word's top bit down
        into the capacity-clamped list.
        """

        capacity = cutlass.const_expr(self.list_capacity)
        bit0 = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
        bit1 = (lane & cutlass.Int32(2)) != cutlass.Int32(0)
        bit2 = (lane & cutlass.Int32(4)) != cutlass.Int32(0)
        lane_batch = lane >> cutlass.Int32(3)
        words = (eligible + cutlass.Int32(31)) // cutlass.Int32(32)
        rounds = (words + cutlass.Int32(31)) // cutlass.Int32(32)
        survivors = cutlass.Int32(0)
        for r in range(rounds):
            word_base = r * cutlass.Int32(32)
            mine = cutlass.Uint32(0)
            for k in cutlass.range_constexpr(4):
                word0 = word_base + cutlass.Int32(8 * k)
                if word0 < words:
                    values = cute.make_rmem_tensor((8,), cutlass.Float32)
                    for j in cutlass.range_constexpr(8):
                        values[j] = sRow[
                            (word0 + cutlass.Int32(j)) * cutlass.Int32(32) + lane
                        ].to(cutlass.Float32)
                    ballots = cute.make_rmem_tensor((8,), cutlass.Uint32)
                    for j in cutlass.range_constexpr(8):
                        ballots[j] = cutlass.Uint32(
                            cute.arch.vote_ballot_sync(values[j] >= threshold)
                        )
                    pair0 = ballots[0]
                    if bit0:
                        pair0 = ballots[1]
                    pair1 = ballots[2]
                    if bit0:
                        pair1 = ballots[3]
                    pair2 = ballots[4]
                    if bit0:
                        pair2 = ballots[5]
                    pair3 = ballots[6]
                    if bit0:
                        pair3 = ballots[7]
                    if bit1:
                        pair0 = pair1
                        pair2 = pair3
                    if bit2:
                        pair0 = pair2
                    if lane_batch == cutlass.Int32(k):
                        mine = pair0
            # Mask scores at or beyond ``eligible`` in this lane's word.
            word = word_base + lane
            valid = eligible - word * cutlass.Int32(32)
            if valid < cutlass.Int32(32):
                keep_mask = cutlass.Uint32(0)
                if valid > cutlass.Int32(0):
                    keep_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(valid)
                    ) - cutlass.Uint32(1)
                mine = mine & keep_mask
            count = cutlass.Int32(cute.arch.popc(mine))
            inclusive = _warp_scan_inclusive(count, lane, 32)
            pos = survivors + inclusive
            survivors = survivors + cute.arch.shuffle_sync(inclusive, 31)
            id_base = word * cutlass.Int32(32)
            while mine != cutlass.Uint32(0):
                top = cute.arch.bfind(mine)
                pos = pos - cutlass.Int32(1)
                if pos < cutlass.Int32(capacity):
                    sIdx[pos] = cutlass.Uint16(id_base + cutlass.Int32(top))
                mine = mine ^ (cutlass.Uint32(1) << top)
        cute.arch.sync_warp()
        return survivors

    @cute.jit
    def _gather_histogram(
        self,
        sRow: cute.Tensor,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        sHist: cute.Tensor,
        listed: cutlass.Int32,
        t_key: cutlass.Uint32,
        lane: cutlass.Int32,
    ):
        """Gather the survivors' exact keys into a log-binned histogram above t_key."""

        for s in range(lane, listed, 32):
            key = self._key_of(sRow, cutlass.Int32(sIdx[s]))
            sKeys[s] = key
            _hist_add(sHist, self._log_bin(key - t_key))
        cute.arch.sync_warp()

    @cute.jit
    def _descend(
        self,
        listed: cutlass.Int32,
        lo: cutlass.Uint32,
        hi: cutlass.Uint32,
        above: cutlass.Int32,
        sKeys: cute.Tensor,
        sHist: cute.Tensor,
        lane: cutlass.Int32,
    ):
        """General exact descent over list keys in ``[lo, hi]``: (vstar, ties)."""

        need = cutlass.Int32(self.need)
        vstar = cutlass.Uint32(0)
        ties = cutlass.Int32(0)
        done = cutlass.Int32(0)
        # Tighten to the occupied range first; every round then either
        # finishes or narrows the range below 2**shift with shift <= 24, 16,
        # 8, so four rounds always suffice.
        min_key = cutlass.Uint32(0xFFFFFFFF)
        max_key = cutlass.Uint32(0)
        for pos in range(lane, listed, 32):
            key = cutlass.Uint32(sKeys[pos])
            if key >= lo and key <= hi:
                if key < min_key:
                    min_key = key
                if key > max_key:
                    max_key = key
        lo = cute.arch.warp_redux_sync(min_key, "umin")
        hi = cute.arch.warp_redux_sync(max_key, "umax")
        for _round in cutlass.range_constexpr(4):
            if done == cutlass.Int32(0):
                key_range = hi - lo
                if key_range == cutlass.Uint32(0):
                    vstar = lo
                    ties = need - above
                    done = cutlass.Int32(1)
                else:
                    shift = _bin_shift(key_range)
                    cute.arch.sync_warp()
                    self._clear_hist(sHist, lane)
                    cute.arch.sync_warp()
                    for pos in range(lane, listed, 32):
                        key = cutlass.Uint32(sKeys[pos])
                        if key >= lo and key <= hi:
                            _hist_add(sHist, cutlass.Int32((key - lo) >> shift))
                    cute.arch.sync_warp()
                    found_bin, found_above, found_count = _find_bin(
                        sHist, need - above, lane
                    )
                    bin_lo = lo + (cutlass.Uint32(found_bin) << shift)
                    above = above + found_above
                    if shift == cutlass.Uint32(0):
                        vstar = bin_lo
                        ties = need - above
                        done = cutlass.Int32(1)
                    elif above + found_count == need:
                        # The whole threshold bin is selected: no tie cut.
                        vstar = bin_lo - cutlass.Uint32(1)
                        ties = cutlass.Int32(0)
                        done = cutlass.Int32(1)
                    else:
                        # Saturating form: never wraps past 0xFFFFFFFF.
                        bin_span = (cutlass.Uint32(1) << shift) - cutlass.Uint32(1)
                        bin_hi = hi
                        if hi - bin_lo > bin_span:
                            bin_hi = bin_lo + bin_span
                        min_key = cutlass.Uint32(0xFFFFFFFF)
                        max_key = cutlass.Uint32(0)
                        for pos in range(lane, listed, 32):
                            key = cutlass.Uint32(sKeys[pos])
                            if key >= bin_lo and key <= bin_hi:
                                if key < min_key:
                                    min_key = key
                                if key > max_key:
                                    max_key = key
                        lo = cute.arch.warp_redux_sync(min_key, "umin")
                        hi = cute.arch.warp_redux_sync(max_key, "umax")
        return vstar, ties

    @cute.jit
    def _tie_cutoff_id(
        self,
        listed: cutlass.Int32,
        vstar: cutlass.Uint32,
        ties: cutlass.Int32,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        sScratch: cute.Tensor,
        lane: cutlass.Int32,
    ) -> cutlass.Int32:
        """Block id of the ``ties``-th key equal to ``vstar`` (ids ascend)."""

        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        if lane == cutlass.Int32(0):
            sScratch[0] = cutlass.Int32(-1)
        cute.arch.sync_warp()
        eq_seen = cutlass.Int32(0)
        for base in range(0, listed, 32):
            pos = base + lane
            is_eq = cutlass.Boolean(False)
            if pos < listed:
                is_eq = cutlass.Uint32(sKeys[pos]) == vstar
            eq_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_eq))
            rank = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits & lt_mask))
            if is_eq and rank == ties - cutlass.Int32(1):
                sScratch[0] = cutlass.Int32(sIdx[pos])
            eq_seen = eq_seen + cutlass.Int32(cute.arch.popc(eq_bits))
        cute.arch.sync_warp()
        cut = sScratch[0]
        cute.arch.sync_warp()
        return cut

    @cute.jit
    def _resolve_list(
        self,
        listed: cutlass.Int32,
        t_key: cutlass.Uint32,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        sHist: cute.Tensor,
        sMemKey: cute.Tensor,
        sMemIdx: cute.Tensor,
        lane: cutlass.Int32,
    ):
        """Exact cutoff (vstar, id_cut) from the gathered log-binned histogram.

        Winners are keys above ``vstar`` plus keys equal to ``vstar`` with
        block id at most ``id_cut``.  A split threshold bin of at most one warp
        of members is ranked pairwise by (key desc, id asc); larger ones fall
        back to the general descent.
        """

        need = cutlass.Int32(self.need)
        found_bin, found_above, found_count = _find_bin(sHist, need, lane)
        bin_lo = self._log_bin_lo(found_bin)
        bin_hi = cutlass.Uint32(0xFFFFFFFF)
        if found_bin < cutlass.Int32(239):
            bin_hi = self._log_bin_lo(found_bin + cutlass.Int32(1)) - cutlass.Uint32(1)
        remaining = need - found_above
        # Whole threshold bin selected: every key >= t_key + bin_lo wins.
        vstar = t_key + bin_lo
        id_cut = cutlass.Int32(0x7FFFFFFF)
        if remaining < found_count:
            if found_count <= cutlass.Int32(32):
                lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
                members = cutlass.Int32(0)
                for base in range(0, listed, 32):
                    pos = base + lane
                    offset = cutlass.Uint32(0xFFFFFFFF)
                    key = cutlass.Uint32(0)
                    if pos < listed:
                        key = cutlass.Uint32(sKeys[pos])
                        offset = key - t_key
                    in_bin = offset >= bin_lo and offset <= bin_hi and pos < listed
                    in_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(in_bin))
                    if in_bin:
                        slot = members + cutlass.Int32(
                            cute.arch.popc(in_bits & lt_mask)
                        )
                        sMemKey[slot] = key
                        sMemIdx[slot] = cutlass.Int32(sIdx[pos])
                    members = members + cutlass.Int32(cute.arch.popc(in_bits))
                cute.arch.sync_warp()
                my_key = cutlass.Uint32(0)
                my_idx = cutlass.Int32(0x7FFFFFFF)
                if lane < members:
                    my_key = cutlass.Uint32(sMemKey[lane])
                    my_idx = sMemIdx[lane]
                rank = cutlass.Int32(0)
                for i in range(members):
                    other_key = cute.arch.shuffle_sync(my_key, i)
                    other_idx = cute.arch.shuffle_sync(my_idx, i)
                    if other_key > my_key or (
                        other_key == my_key and other_idx < my_idx
                    ):
                        rank = rank + cutlass.Int32(1)
                is_cut = lane < members and rank == remaining - cutlass.Int32(1)
                owner = cutlass.Int32(
                    cute.arch.bfind(cutlass.Uint32(cute.arch.vote_ballot_sync(is_cut)))
                )
                vstar = cute.arch.shuffle_sync(my_key, owner)
                id_cut = cute.arch.shuffle_sync(my_idx, owner)
                cute.arch.sync_warp()
            else:
                key_hi = t_key + bin_hi
                if key_hi < t_key:
                    key_hi = cutlass.Uint32(0xFFFFFFFF)
                vstar, ties = self._descend(
                    listed, t_key + bin_lo, key_hi, found_above, sKeys, sHist, lane
                )
                id_cut = self._tie_cutoff_id(
                    listed, vstar, ties, sKeys, sIdx, sMemIdx, lane
                )
        return vstar, id_cut

    @cute.jit
    def _emit_list(
        self,
        listed: cutlass.Int32,
        vstar: cutlass.Uint32,
        id_cut: cutlass.Int32,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """Write the winners in ascending block order, then the frontier."""

        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        out_row = mTopkIdx[(q_global, None)]
        out_pos = cutlass.Int32(self.init_blocks)
        for base in range(0, listed, 32):
            pos = base + lane
            key = cutlass.Uint32(0)
            idx = cutlass.Int32(0)
            if pos < listed:
                key = cutlass.Uint32(sKeys[pos])
                idx = cutlass.Int32(sIdx[pos])
            win = pos < listed and (key > vstar or (key == vstar and idx <= id_cut))
            win_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(win))
            if win:
                out_row[out_pos + cutlass.Int32(cute.arch.popc(win_bits & lt_mask))] = (
                    idx
                )
            out_pos = out_pos + cutlass.Int32(cute.arch.popc(win_bits))
        if lane == cutlass.Int32(0):
            out_row[self.topk - 1] = eligible
            mTopkLength[q_global] = cutlass.Int32(self.topk)
        if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
            _store_forced_row(
                out_row, eligible, lane, self.topk, self.init_blocks, self.local_blocks
            )

    # ---------------------------------------------------------------- launch
    @cute.jit
    def launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        esz = cutlass.const_expr(2 if mTopkScore.element_type == cutlass.Float16 else 4)
        # The slot holds one row of the public row stride, rounded up so whole
        # filter batches and bound-pass chunks never leave it, and at most the
        # tier's blocks: on a score-row stride above the tier no row's staged
        # prefix reaches past them.
        granule = cutlass.const_expr(self.slot_granule)
        row_stride = cutlass.Int32(mTopkScore.shape[1])
        slot_elems = (
            (row_stride + cutlass.Int32(granule - 1))
            // cutlass.Int32(granule)
            * cutlass.Int32(granule)
        )
        if slot_elems > cutlass.Int32(self.max_slot_elems):
            slot_elems = cutlass.Int32(self.max_slot_elems)
        cta_smem = cutlass.Int32(self.slot_offset) + slot_elems * cutlass.Int32(esz)
        # Resident single-warp CTAs per SM from the queried per-SM shared
        # memory (1 KiB per CTA is reserved by the driver) and CTA limit.
        ctas_per_sm = cutlass.Int32(self.max_smem_per_sm) // (
            cta_smem + cutlass.Int32(1024)
        )
        if ctas_per_sm > cutlass.Int32(self.max_ctas_per_sm):
            ctas_per_sm = cutlass.Int32(self.max_ctas_per_sm)
        if ctas_per_sm < cutlass.Int32(1):
            ctas_per_sm = cutlass.Int32(1)
        resident = cutlass.Int32(self.sm_count) * ctas_per_sm
        # Rows per CTA: as many as keep at least two resident waves of CTAs.
        rows_per_cta = max_seqlen_q // (resident * cutlass.Int32(2))
        if rows_per_cta > cutlass.Int32(self.max_rows_per_cta):
            rows_per_cta = cutlass.Int32(self.max_rows_per_cta)
        if rows_per_cta < cutlass.Int32(1):
            rows_per_cta = cutlass.Int32(1)
        grid_x = (max_seqlen_q + rows_per_cta - cutlass.Int32(1)) // rows_per_cta
        self.bulk_kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
            rows_per_cta,
            slot_elems,
        ).launch(
            grid=(grid_x, batch, 1),
            block=(32, 1, 1),
            smem=cta_smem,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def bulk_kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
        rows_per_cta: cutlass.Int32,
        slot_elems: cutlass.Int32,
    ):
        lane, _, _ = cute.arch.thread_idx()
        task_idx, batch_idx, _ = cute.arch.block_idx()
        capacity = cutlass.const_expr(self.list_capacity)
        is_fp16 = cutlass.const_expr(mTopkScore.element_type == cutlass.Float16)

        smem = SmemAllocator()
        sMbar = smem.allocate_tensor(
            element_type=cutlass.Int64,
            layout=cute.make_layout((1,)),
            byte_alignment=128,
        )
        sHist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_bins,)),
            byte_alignment=128,
        )
        sKeys = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((capacity,)),
            byte_alignment=128,
        )
        sIdx = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout((capacity,)),
            byte_alignment=128,
        )
        sMemKey = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((32,)),
            byte_alignment=128,
        )
        sMemIdx = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((32,)),
            byte_alignment=128,
        )
        sSlotHead = smem.allocate_tensor(
            element_type=mTopkScore.element_type,
            layout=cute.make_layout((128,)),
            byte_alignment=128,
        )
        # The slot starts at ``sSlotHead`` and holds ``slot_elems`` scores,
        # past the end of the static allocations; the launch's ``smem`` size
        # (``slot_offset`` plus the slot) covers it.
        sRow = cute.make_tensor(sSlotHead.iterator, cute.make_layout((slot_elems,)))
        slot_addr = _smem_u32_addr(sSlotHead.iterator)
        mbar_ptr = sMbar.iterator

        q_start, seq_q, seq_k = _request_rows(
            mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
        )

        if lane == cutlass.Int32(0):
            cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            # Every consumer of the TopK waits for this grid before reading it,
            # so it may launch and set up now.
            cute.arch.griddepcontrol_launch_dependents()

        # Longest (latest) rows first: causal rows grow with the query index.
        row_base = max_seqlen_q - cutlass.Int32(1) - task_idx * rows_per_cta
        phase = cutlass.Int32(0)
        issued = cutlass.Int32(0)
        for k in range(rows_per_cta):
            q_local = row_base - k
            next_local = q_local - cutlass.Int32(1)
            row_valid = q_local >= cutlass.Int32(0) and q_local < seq_q
            next_valid = (
                k + cutlass.Int32(1) < rows_per_cta
                and next_local >= cutlass.Int32(0)
                and next_local < seq_q
            )
            visible_blocks = _row_visible_blocks(
                mRowVisibleBlocks, q_start, seq_q, seq_k, q_local, self.block_size
            )
            # The next row's bounds only decide whether to stage it ahead: a
            # row-table entry is loaded here, early; the cu_seqlens form
            # derives it arithmetically where it is used.
            next_visible = cutlass.Int32(0)
            if cutlass.const_expr(mRowVisibleBlocks is not None):
                next_visible = _row_visible_blocks(
                    mRowVisibleBlocks,
                    q_start,
                    seq_q,
                    seq_k,
                    next_local,
                    self.block_size,
                )
            q_global = q_start + q_local
            if row_valid:
                if visible_blocks > cutlass.Int32(self.topk):
                    eligible = visible_blocks - cutlass.Int32(1)
                    if issued == cutlass.Int32(0):
                        self._issue_row(
                            mTopkScore, q_global, eligible, slot_addr, mbar_ptr, lane
                        )
                    self._stage_tail(mTopkScore, sRow, q_global, eligible, lane)
                    cute.arch.mbarrier_wait(mbar_ptr, phase)
                    phase = phase ^ cutlass.Int32(1)
                    cute.arch.sync_warp()

                    # 1. bound: the 127th largest of 256 disjoint group maxima.
                    group_keys = cute.make_rmem_tensor((8,), cutlass.Uint32)
                    if cutlass.const_expr(is_fp16):
                        self._group_keys_fp16(sRow, eligible, lane, group_keys)
                    else:
                        self._group_keys_fp32(sRow, eligible, lane, group_keys)
                    t_key, kmax = self._lower_bound_key(
                        is_fp16, group_keys, sHist, lane
                    )
                    threshold = cutlass.Float32(0.0)
                    if cutlass.const_expr(is_fp16):
                        threshold = _key16_to_float(t_key)
                    else:
                        threshold = _key32_to_float(t_key)
                    self._clear_hist(sHist, lane)
                    cute.arch.sync_warp()
                    # 2. filter: ascending survivor ids.
                    survivors = self._filter_compact(
                        sRow, sIdx, threshold, eligible, lane
                    )

                    issued = cutlass.Int32(0)
                    if survivors <= cutlass.Int32(capacity):
                        # 3. exact keys + log-binned histogram above t_key.
                        self._gather_histogram(
                            sRow, sKeys, sIdx, sHist, survivors, t_key, lane
                        )
                        # The staged row is no longer read: stage the next one.
                        if next_valid:
                            if cutlass.const_expr(mRowVisibleBlocks is None):
                                next_visible = _row_visible_blocks(
                                    None,
                                    q_start,
                                    seq_q,
                                    seq_k,
                                    next_local,
                                    self.block_size,
                                )
                            if next_visible > cutlass.Int32(self.topk):
                                self._issue_row(
                                    mTopkScore,
                                    q_global - cutlass.Int32(1),
                                    next_visible - cutlass.Int32(1),
                                    slot_addr,
                                    mbar_ptr,
                                    lane,
                                )
                                issued = cutlass.Int32(1)
                        # 4. exact cutoff and ordered emit.
                        vstar, id_cut = self._resolve_list(
                            survivors,
                            t_key,
                            sKeys,
                            sIdx,
                            sHist,
                            sMemKey,
                            sMemIdx,
                            lane,
                        )
                        self._emit_list(
                            survivors,
                            vstar,
                            id_cut,
                            sKeys,
                            sIdx,
                            mTopkIdx,
                            mTopkLength,
                            q_global,
                            eligible,
                            lane,
                        )
                    else:
                        self._resolve_and_store(
                            False,
                            eligible,
                            t_key,
                            kmax,
                            sRow,
                            sKeys,
                            sIdx,
                            sHist,
                            mTopkIdx,
                            mTopkLength,
                            q_global,
                            eligible,
                            lane,
                        )
                    cute.arch.sync_warp()
                else:
                    # Rows of at most TopK visible blocks take every block and
                    # are never staged, so ``issued`` is clear whenever one is
                    # reached.
                    _store_short_row(
                        mTopkIdx, mTopkLength, q_global, visible_blocks, lane, self.topk
                    )


class _SplitRowSelector(_BulkRowSelector):
    """One query row per CTA: the staged-row selector with its two row-length
    passes split over ``row_warps`` warps, for FP32 launches on long rows.

    The row is staged by one bulk copy exactly as in ``_BulkRowSelector``
    (with ``chunked_stage``, one bulk copy per warp of its contiguous run of
    256-score blocks, each on its own mbarrier).  The bound groups are the
    score positions modulo 256 (exact for rows of at most 256 blocks); every
    warp folds a disjoint subset of the 256-score blocks into the 256 group
    maxima, combined exactly as order keys.  The filter pass hands each warp
    a contiguous range of ballot rounds; its survivors stay in ascending
    block order and the per-warp lists are concatenated in warp order, then
    warp 0 runs the unchanged exact resolution and ordered emit (with
    ``cta_resolve``, every warp runs them for a listed row).  Survivor sets
    above ``list_capacity`` resolve by the exact descent over the staged row.
    """

    def __init__(
        self,
        *,
        row_warps: int,
        cta_resolve: bool = False,
        chunked_stage: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.row_warps = row_warps
        # ``chunked_stage``: every warp bulk-copies its own contiguous run of
        # 256-score blocks on its own mbarrier and folds that run's group
        # maxima as soon as it lands, so the bound pass overlaps the staging
        # instead of following the whole row's copy. Same bound, same result.
        self.chunked_stage = chunked_stage
        self.mbar_count = row_warps if chunked_stage else 1
        # ``cta_resolve``: the exact cutoff and the ordered emit of a listed
        # row run on every warp (one listed survivor per thread) instead of
        # warp 0 alone; same winners, ties and output order.
        self.cta_resolve = cta_resolve
        # Near-tie rows can leave a few hundred survivors above the bound;
        # a deeper list keeps them off the whole-row exact descent. Four-warp
        # CTAs (many-row launches, several CTAs per SM) keep shorter merged
        # and per-warp lists: the smaller static footprint keeps more rows
        # resident per SM. A warp whose survivors overflow its list, like a
        # merged list above ``list_capacity``, sends the row to the exact
        # descent over the staged row.
        self.list_capacity = 256 if row_warps <= 4 else 512
        self.warp_capacity = 128 if row_warps <= 4 else self.list_capacity
        # The group maxima are dead once the bound is published, before any
        # warp fills its survivor list: both share one region.
        self.part_bytes = max(256 * 4, row_warps * self.warp_capacity * 2)
        offset = 0
        for size, alignment in (
            (8 * self.mbar_count, 128),  # mbarriers
            (self.num_bins * 4, 128),  # histogram
            (self.list_capacity * 4, 128),  # survivor keys
            (self.list_capacity * 2, 128),  # survivor block ids
            (32 * 4, 128),  # threshold-bin member keys
            (32 * 4, 128),  # threshold-bin member ids
            (self.part_bytes, 128),  # group maxima keys / per-warp survivor ids
            (row_warps * 4, 128),  # per-warp survivor counts
            (2 * 4, 128),  # bound key and maximum key
            *([(4 * 4, 128)] if cta_resolve else []),  # threshold-bin member count
        ):
            offset = (offset + alignment - 1) // alignment * alignment
            offset += size
        # One spare 128-byte granule above the static allocations.
        self.slot_offset = (offset + 127) // 128 * 128 + 128
        if cta_resolve and self.list_capacity > 32 * row_warps:
            raise ValueError("cta_resolve needs one listed survivor per thread")

    @cute.jit
    def _resolve_emit_list_cta(
        self,
        listed: cutlass.Int32,
        t_key: cutlass.Uint32,
        sKeys: cute.Tensor,
        sIdx: cute.Tensor,
        sHist: cute.Tensor,
        sMemKey: cute.Tensor,
        sMemIdx: cute.Tensor,
        sMemCount: cute.Tensor,
        sWarpCount: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        tidx: cutlass.Int32,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """``_resolve_list`` then ``_emit_list`` with every warp of the CTA.

        Thread ``t`` owns listed survivor ``t``. Every warp reads the same
        threshold bin from the gathered histogram; a split bin of at most one
        warp of members is gathered by its owners (any order: the members
        are ranked by (key desc, id asc)) and ranked in every warp, so no
        barrier publishes the cutoff. Larger bins take warp 0's general
        descent. The winners' ascending positions come from per-warp ballot
        counts (the list is in ascending block order), then the frontier.
        Call it from every thread after the barrier that publishes the list
        and its histogram; ``sMemCount[0]`` is zero and ``sWarpCount`` dead.
        """

        need = cutlass.Int32(self.need)
        found_bin, found_above, found_count = _find_bin(sHist, need, lane)
        bin_lo = self._log_bin_lo(found_bin)
        bin_hi = cutlass.Uint32(0xFFFFFFFF)
        if found_bin < cutlass.Int32(239):
            bin_hi = self._log_bin_lo(found_bin + cutlass.Int32(1)) - cutlass.Uint32(1)
        remaining = need - found_above
        # Whole threshold bin selected: every key >= t_key + bin_lo wins.
        vstar = t_key + bin_lo
        id_cut = cutlass.Int32(0x7FFFFFFF)
        key = cutlass.Uint32(0)
        idx = cutlass.Int32(0)
        if tidx < listed:
            key = cutlass.Uint32(sKeys[tidx])
            idx = cutlass.Int32(sIdx[tidx])
        if remaining < found_count:
            if found_count <= cutlass.Int32(32):
                offset = key - t_key
                if tidx < listed and offset >= bin_lo and offset <= bin_hi:
                    slot = cute.arch.atomic_add(
                        (sMemCount.iterator + 0).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                    sMemKey[slot] = key
                    sMemIdx[slot] = idx
                cute.arch.sync_threads()
                my_key = cutlass.Uint32(0)
                my_idx = cutlass.Int32(0x7FFFFFFF)
                if lane < found_count:
                    my_key = cutlass.Uint32(sMemKey[lane])
                    my_idx = sMemIdx[lane]
                rank = cutlass.Int32(0)
                for i in cutlass.range_constexpr(32):
                    if cutlass.Int32(i) < found_count:
                        other_key = cutlass.Uint32(sMemKey[i])
                        other_idx = sMemIdx[i]
                        if other_key > my_key or (
                            other_key == my_key and other_idx < my_idx
                        ):
                            rank = rank + cutlass.Int32(1)
                is_cut = lane < found_count and rank == remaining - cutlass.Int32(1)
                owner = cutlass.Int32(
                    cute.arch.bfind(cutlass.Uint32(cute.arch.vote_ballot_sync(is_cut)))
                )
                vstar = cute.arch.shuffle_sync(my_key, owner)
                id_cut = cute.arch.shuffle_sync(my_idx, owner)
            else:
                # Every warp has read the histogram the descent rebins.
                cute.arch.sync_threads()
                if warp == cutlass.Int32(0):
                    key_hi = t_key + bin_hi
                    if key_hi < t_key:
                        key_hi = cutlass.Uint32(0xFFFFFFFF)
                    cut_key, ties = self._descend(
                        listed, t_key + bin_lo, key_hi, found_above, sKeys, sHist, lane
                    )
                    cut_id = self._tie_cutoff_id(
                        listed, cut_key, ties, sKeys, sIdx, sMemIdx, lane
                    )
                    cute.arch.sync_warp()
                    if lane == cutlass.Int32(0):
                        sMemKey[0] = cut_key
                        sMemIdx[0] = cut_id
                cute.arch.sync_threads()
                vstar = cutlass.Uint32(sMemKey[0])
                id_cut = sMemIdx[0]
        win = tidx < listed and (key > vstar or (key == vstar and idx <= id_cut))
        win_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(win))
        if lane == cutlass.Int32(0):
            sWarpCount[warp] = cutlass.Int32(cute.arch.popc(win_bits))
        cute.arch.sync_threads()
        lower = cutlass.Int32(0)
        if lane < warp:
            lower = sWarpCount[lane]
        out_base = _warp_sum_s32(lower) + cutlass.Int32(self.init_blocks)
        out_row = mTopkIdx[(q_global, None)]
        if win:
            lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
            out_row[out_base + cutlass.Int32(cute.arch.popc(win_bits & lt_mask))] = idx
        if tidx == cutlass.Int32(0):
            out_row[self.topk - 1] = eligible
            mTopkLength[q_global] = cutlass.Int32(self.topk)
        if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
            if warp == cutlass.Int32(0):
                _store_forced_row(
                    out_row, eligible, lane, self.topk, self.init_blocks, self.local_blocks
                )

    @cute.jit
    def _stage_group_keys_chunk(
        self,
        mTopkScore: cute.Tensor,
        sRow: cute.Tensor,
        q_global: cutlass.Int32,
        eligible: cutlass.Int32,
        slot_addr: cutlass.Int32,
        mbar_ptr,
        lane: cutlass.Int32,
        warp: cutlass.Int32,
        group_keys: cute.Tensor,
    ):
        """Stage this warp's run of 256-score blocks and fold its group maxima.

        Warp ``w`` owns the contiguous blocks ``[w * per, (w + 1) * per)``.
        Lane 0 bulk-copies their 16-byte-granular eligible prefix on the
        warp's own mbarrier; the warp owning the row's last block fills the
        sub-vector tail and the -inf padding itself, so the warp reads only
        what it staged. The groups are the positions modulo 256, as in
        ``_group_keys_split``; only which warp folds a block changes.
        """

        num_warps = cutlass.const_expr(self.row_warps)
        blocks = (eligible + cutlass.Int32(255)) // cutlass.Int32(256)
        per = (blocks + cutlass.Int32(num_warps - 1)) // cutlass.Int32(num_warps)
        blk_begin = warp * per
        blk_end = blk_begin + per
        if blk_end > blocks:
            blk_end = blocks
        bulk_elems = eligible & cutlass.Int32(-4)
        elem_begin = blk_begin * cutlass.Int32(256)
        elem_end = blk_end * cutlass.Int32(256)
        if elem_end > bulk_elems:
            elem_end = bulk_elems
        warp_mbar = mbar_ptr + warp
        if lane == cutlass.Int32(0):
            cute.arch.fence_proxy("async.shared", space="cta")
            if elem_end > elem_begin:
                nbytes = (elem_end - elem_begin) * cutlass.Int32(4)
                cute.arch.mbarrier_arrive_and_expect_tx(warp_mbar, nbytes)
                src = cutlass.Int64(
                    llvm.ptrtoint(
                        cutlass.Int64.mlir_type,
                        mTopkScore[(q_global, None)].iterator.llvm_ptr,
                    )
                ) + cutlass.Int64(elem_begin) * cutlass.Int64(4)
                _bulk_load_row(
                    slot_addr + elem_begin * cutlass.Int32(4),
                    src,
                    nbytes,
                    _smem_u32_addr(warp_mbar),
                )
            else:
                cute.arch.mbarrier_arrive(warp_mbar)
        if blk_begin < blocks and blk_end == blocks:
            self._stage_tail(mTopkScore, sRow, q_global, eligible, lane)
        cute.arch.mbarrier_wait(warp_mbar, cutlass.Int32(0))
        # Publish the tail and padding stores to the warp's other lanes.
        cute.arch.sync_warp()

        neg_inf = cutlass.Float32(-float("inf"))
        acc = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc.fill(neg_inf)
        for blk in range(blk_begin, blk_end):
            base = blk * cutlass.Int32(256) + lane
            for u in cutlass.range_constexpr(8):
                acc[u] = cute.arch.fmax(
                    acc[u], sRow[base + cutlass.Int32(32 * u)].to(cutlass.Float32)
                )
        for g in cutlass.range_constexpr(8):
            group_keys[g] = _ordered_key32(acc[g])

    @cute.jit
    def _group_keys_split(
        self,
        sRow: cute.Tensor,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        warp: cutlass.Int32,
        group_keys: cute.Tensor,
    ):
        """This warp's share of the 256 disjoint group maxima (8 per lane).

        Group ``32 * u + lane`` holds the scores whose position is congruent
        to it modulo 256, so rows of at most 256 blocks bound exactly.  Warp
        ``w`` folds the 256-score blocks ``w, w + row_warps, ...``; the slot
        padding up to the 256-score granule reads as -inf.
        """

        neg_inf = cutlass.Float32(-float("inf"))
        acc = cute.make_rmem_tensor((8,), cutlass.Float32)
        acc.fill(neg_inf)
        blocks = (eligible + cutlass.Int32(255)) // cutlass.Int32(256)
        for blk in range(warp, blocks, self.row_warps):
            base = blk * cutlass.Int32(256) + lane
            for u in cutlass.range_constexpr(8):
                acc[u] = cute.arch.fmax(
                    acc[u], sRow[base + cutlass.Int32(32 * u)].to(cutlass.Float32)
                )
        for g in cutlass.range_constexpr(8):
            group_keys[g] = _ordered_key32(acc[g])

    @cute.jit
    def _filter_compact_range(
        self,
        sRow: cute.Tensor,
        sIdx: cute.Tensor,
        threshold: cutlass.Float32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        round_begin: cutlass.Int32,
        round_end: cutlass.Int32,
    ) -> cutlass.Int32:
        """``_filter_compact`` over ballot rounds ``[round_begin, round_end)``."""

        capacity = cutlass.const_expr(self.warp_capacity)
        bit0 = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
        bit1 = (lane & cutlass.Int32(2)) != cutlass.Int32(0)
        bit2 = (lane & cutlass.Int32(4)) != cutlass.Int32(0)
        lane_batch = lane >> cutlass.Int32(3)
        words = (eligible + cutlass.Int32(31)) // cutlass.Int32(32)
        survivors = cutlass.Int32(0)
        for r in range(round_begin, round_end):
            word_base = r * cutlass.Int32(32)
            mine = cutlass.Uint32(0)
            for k in cutlass.range_constexpr(4):
                word0 = word_base + cutlass.Int32(8 * k)
                if word0 < words:
                    values = cute.make_rmem_tensor((8,), cutlass.Float32)
                    for j in cutlass.range_constexpr(8):
                        values[j] = sRow[
                            (word0 + cutlass.Int32(j)) * cutlass.Int32(32) + lane
                        ].to(cutlass.Float32)
                    ballots = cute.make_rmem_tensor((8,), cutlass.Uint32)
                    for j in cutlass.range_constexpr(8):
                        ballots[j] = cutlass.Uint32(
                            cute.arch.vote_ballot_sync(values[j] >= threshold)
                        )
                    pair0 = ballots[0]
                    if bit0:
                        pair0 = ballots[1]
                    pair1 = ballots[2]
                    if bit0:
                        pair1 = ballots[3]
                    pair2 = ballots[4]
                    if bit0:
                        pair2 = ballots[5]
                    pair3 = ballots[6]
                    if bit0:
                        pair3 = ballots[7]
                    if bit1:
                        pair0 = pair1
                        pair2 = pair3
                    if bit2:
                        pair0 = pair2
                    if lane_batch == cutlass.Int32(k):
                        mine = pair0
            # Mask scores at or beyond ``eligible`` in this lane's word.
            word = word_base + lane
            valid = eligible - word * cutlass.Int32(32)
            if valid < cutlass.Int32(32):
                keep_mask = cutlass.Uint32(0)
                if valid > cutlass.Int32(0):
                    keep_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(valid)
                    ) - cutlass.Uint32(1)
                mine = mine & keep_mask
            count = cutlass.Int32(cute.arch.popc(mine))
            inclusive = _warp_scan_inclusive(count, lane, 32)
            pos = survivors + inclusive
            survivors = survivors + cute.arch.shuffle_sync(inclusive, 31)
            id_base = word * cutlass.Int32(32)
            while mine != cutlass.Uint32(0):
                top = cute.arch.bfind(mine)
                pos = pos - cutlass.Int32(1)
                if pos < cutlass.Int32(capacity):
                    sIdx[pos] = cutlass.Uint16(id_base + cutlass.Int32(top))
                mine = mine ^ (cutlass.Uint32(1) << top)
        cute.arch.sync_warp()
        return survivors

    @cute.jit
    def _filter_compact_words(
        self,
        sRow: cute.Tensor,
        sIdx: cute.Tensor,
        threshold: cutlass.Float32,
        eligible: cutlass.Int32,
        lane: cutlass.Int32,
        word_begin: cutlass.Int32,
        word_end: cutlass.Int32,
    ) -> cutlass.Int32:
        """``_filter_compact`` over ballot words ``[word_begin, word_end)``.

        ``word_begin`` is a multiple of 8 words (one 256-score batch). A round
        covers the 32 words from its base (lane ``l`` owns word ``base + l``);
        batches at or past ``word_end`` belong to the next warp and are
        skipped, so their owner lanes contribute no survivors.
        """

        capacity = cutlass.const_expr(self.warp_capacity)
        bit0 = (lane & cutlass.Int32(1)) != cutlass.Int32(0)
        bit1 = (lane & cutlass.Int32(2)) != cutlass.Int32(0)
        bit2 = (lane & cutlass.Int32(4)) != cutlass.Int32(0)
        lane_batch = lane >> cutlass.Int32(3)
        rounds = (word_end - word_begin + cutlass.Int32(31)) // cutlass.Int32(32)
        survivors = cutlass.Int32(0)
        for r in range(rounds):
            word_base = word_begin + r * cutlass.Int32(32)
            mine = cutlass.Uint32(0)
            for k in cutlass.range_constexpr(4):
                word0 = word_base + cutlass.Int32(8 * k)
                if word0 < word_end:
                    values = cute.make_rmem_tensor((8,), cutlass.Float32)
                    for j in cutlass.range_constexpr(8):
                        values[j] = sRow[
                            (word0 + cutlass.Int32(j)) * cutlass.Int32(32) + lane
                        ].to(cutlass.Float32)
                    ballots = cute.make_rmem_tensor((8,), cutlass.Uint32)
                    for j in cutlass.range_constexpr(8):
                        ballots[j] = cutlass.Uint32(
                            cute.arch.vote_ballot_sync(values[j] >= threshold)
                        )
                    pair0 = ballots[0]
                    if bit0:
                        pair0 = ballots[1]
                    pair1 = ballots[2]
                    if bit0:
                        pair1 = ballots[3]
                    pair2 = ballots[4]
                    if bit0:
                        pair2 = ballots[5]
                    pair3 = ballots[6]
                    if bit0:
                        pair3 = ballots[7]
                    if bit1:
                        pair0 = pair1
                        pair2 = pair3
                    if bit2:
                        pair0 = pair2
                    if lane_batch == cutlass.Int32(k):
                        mine = pair0
            # Mask scores at or beyond ``eligible`` in this lane's word.
            word = word_base + lane
            valid = eligible - word * cutlass.Int32(32)
            if valid < cutlass.Int32(32):
                keep_mask = cutlass.Uint32(0)
                if valid > cutlass.Int32(0):
                    keep_mask = (
                        cutlass.Uint32(1) << cutlass.Uint32(valid)
                    ) - cutlass.Uint32(1)
                mine = mine & keep_mask
            count = cutlass.Int32(cute.arch.popc(mine))
            inclusive = _warp_scan_inclusive(count, lane, 32)
            pos = survivors + inclusive
            survivors = survivors + cute.arch.shuffle_sync(inclusive, 31)
            id_base = word * cutlass.Int32(32)
            while mine != cutlass.Uint32(0):
                top = cute.arch.bfind(mine)
                pos = pos - cutlass.Int32(1)
                if pos < cutlass.Int32(capacity):
                    sIdx[pos] = cutlass.Uint16(id_base + cutlass.Int32(top))
                mine = mine ^ (cutlass.Uint32(1) << top)
        cute.arch.sync_warp()
        return survivors

    @cute.jit
    def launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        if cutlass.const_expr(mTopkScore.element_type != cutlass.Float32):
            raise ValueError("the split staged-row selector takes FP32 scores")
        granule = cutlass.const_expr(self.slot_granule)
        row_stride = cutlass.Int32(mTopkScore.shape[1])
        slot_elems = (
            (row_stride + cutlass.Int32(granule - 1))
            // cutlass.Int32(granule)
            * cutlass.Int32(granule)
        )
        # At most the tier's blocks (a score-row stride above the tier).
        if slot_elems > cutlass.Int32(self.max_slot_elems):
            slot_elems = cutlass.Int32(self.max_slot_elems)
        cta_smem = cutlass.Int32(self.slot_offset) + slot_elems * cutlass.Int32(4)
        self.split_kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
            slot_elems,
        ).launch(
            grid=(max_seqlen_q, batch, 1),
            block=(32 * self.row_warps, 1, 1),
            smem=cta_smem,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def split_kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
        slot_elems: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        task_idx, batch_idx, _ = cute.arch.block_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        capacity = cutlass.const_expr(self.list_capacity)
        warp_capacity = cutlass.const_expr(self.warp_capacity)
        num_warps = cutlass.const_expr(self.row_warps)

        smem = SmemAllocator()
        sMbar = smem.allocate_tensor(
            element_type=cutlass.Int64,
            layout=cute.make_layout((self.mbar_count,)),
            byte_alignment=128,
        )
        sHist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_bins,)),
            byte_alignment=128,
        )
        sKeys = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((capacity,)),
            byte_alignment=128,
        )
        sIdx = smem.allocate_tensor(
            element_type=cutlass.Uint16,
            layout=cute.make_layout((capacity,)),
            byte_alignment=128,
        )
        sMemKey = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((32,)),
            byte_alignment=128,
        )
        sMemIdx = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((32,)),
            byte_alignment=128,
        )
        # The 256 group maxima, raised by every warp with an unsigned shared
        # max (order keys: exact and independent of the arrival order). The
        # per-warp survivor lists reuse their region once the bound barrier
        # has passed.
        sPartRegion = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((self.part_bytes // 4,)),
            byte_alignment=128,
        )
        sPart = cute.make_tensor(sPartRegion.iterator, cute.make_layout((256,)))
        sWarpIdx = cute.make_tensor(
            cute.recast_ptr(sPartRegion.iterator, dtype=cutlass.Uint16),
            cute.make_layout((num_warps * warp_capacity,)),
        )
        sWarpCount = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((num_warps,)),
            byte_alignment=128,
        )
        sBound = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((2,)),
            byte_alignment=128,
        )
        sMemCount = None
        if cutlass.const_expr(self.cta_resolve):
            sMemCount = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((4,)),
                byte_alignment=128,
            )
        sSlotHead = smem.allocate_tensor(
            element_type=mTopkScore.element_type,
            layout=cute.make_layout((128,)),
            byte_alignment=128,
        )
        # The slot starts at ``sSlotHead`` and holds ``slot_elems`` scores,
        # past the end of the static allocations; the launch's ``smem`` size
        # (``slot_offset`` plus the slot) covers it.
        sRow = cute.make_tensor(sSlotHead.iterator, cute.make_layout((slot_elems,)))
        slot_addr = _smem_u32_addr(sSlotHead.iterator)
        mbar_ptr = sMbar.iterator

        q_start, seq_q, seq_k = _request_rows(
            mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
        )
        # Longest (latest) rows first: causal rows grow with the query index.
        q_local = max_seqlen_q - cutlass.Int32(1) - task_idx
        row_valid = q_local < seq_q
        # The row's bounds resolve ahead of the validity test and the grid wait.
        visible_blocks = _row_visible_blocks(
            mRowVisibleBlocks, q_start, seq_q, seq_k, q_local, self.block_size
        )
        eligible = visible_blocks - cutlass.Int32(1)
        q_global = q_start + q_local
        # Two disjoint tests rather than nested branches: nesting the ranked
        # path costs the sixteen-warp CTA 47 instead of 40 registers per
        # thread, one resident CTA per SM fewer.
        ranked_row = row_valid and visible_blocks > cutlass.Int32(self.topk)
        short_row = row_valid and visible_blocks <= cutlass.Int32(self.topk)

        # Zero the group maxima (below every order key); the barrier below
        # publishes them before any warp raises them.
        for i in cutlass.range_constexpr((256 + 32 * num_warps - 1) // (32 * num_warps)):
            zero_idx = tidx + cutlass.Int32(i * 32 * num_warps)
            if zero_idx < cutlass.Int32(256):
                sPart[zero_idx] = cutlass.Uint32(0)
        if tidx == cutlass.Int32(0):
            if cutlass.const_expr(self.chunked_stage):
                for w in cutlass.range_constexpr(num_warps):
                    cute.arch.mbarrier_init(mbar_ptr + cutlass.Int32(w), 1)
            else:
                cute.arch.mbarrier_init(mbar_ptr, 1)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.cta_resolve):
                sMemCount[0] = cutlass.Int32(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(num_warps <= 4):
                # A short row reads no score: its CTA releases the dependents
                # before the grid wait (they launch once every CTA has).
                early = cutlass.Int32(0)
                if short_row:
                    early = cutlass.Int32(1)
                if early != cutlass.Int32(0):
                    cute.arch.griddepcontrol_launch_dependents()
                cute.arch.griddepcontrol_wait()
                if early == cutlass.Int32(0):
                    # Every consumer of the TopK waits for this grid before
                    # reading it, so it may launch and set up now.
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                cute.arch.griddepcontrol_wait()
                # Every consumer of the TopK waits for this grid before reading it,
                # so it may launch and set up now.
                cute.arch.griddepcontrol_launch_dependents()

        if ranked_row:
            group_keys = cute.make_rmem_tensor((8,), cutlass.Uint32)
            if cutlass.const_expr(self.chunked_stage):
                # 1. bound: each warp folds its own run as soon as it lands;
                #    the barrier below publishes every run to every warp.
                self._stage_group_keys_chunk(
                    mTopkScore,
                    sRow,
                    q_global,
                    eligible,
                    slot_addr,
                    mbar_ptr,
                    lane,
                    warp,
                    group_keys,
                )
            else:
                if warp == cutlass.Int32(0):
                    self._issue_row(
                        mTopkScore, q_global, eligible, slot_addr, mbar_ptr, lane
                    )
                    self._stage_tail(mTopkScore, sRow, q_global, eligible, lane)
                cute.arch.mbarrier_wait(mbar_ptr, cutlass.Int32(0))
                # Publish warp 0's tail and padding stores to every warp.
                cute.arch.sync_threads()

                # 1. bound: the 127th largest of 256 disjoint group maxima.
                self._group_keys_split(sRow, eligible, lane, warp, group_keys)
            for g in cutlass.range_constexpr(8):
                _shared_max_u32(
                    sPart.iterator + (cutlass.Int32(g * 32) + lane), group_keys[g]
                )
            cute.arch.sync_threads()
            if warp == cutlass.Int32(0):
                for g in cutlass.range_constexpr(8):
                    group_keys[g] = cutlass.Uint32(sPart[cutlass.Int32(g * 32) + lane])
                t_key0, kmax0 = self._lower_bound_key(False, group_keys, sHist, lane)
                if lane == cutlass.Int32(0):
                    sBound[0] = t_key0
                    sBound[1] = kmax0
                # Every warp bins its survivors into this histogram next.
                self._clear_hist(sHist, lane)
            cute.arch.sync_threads()
            t_key = cutlass.Uint32(sBound[0])
            kmax = cutlass.Uint32(sBound[1])
            threshold = _key32_to_float(t_key)

            # 2. filter: contiguous score ranges per warp, ascending ids.
            words = (eligible + cutlass.Int32(31)) // cutlass.Int32(32)
            sWarpList = cute.make_tensor(
                sWarpIdx.iterator + warp * cutlass.Int32(warp_capacity),
                cute.make_layout((warp_capacity,)),
            )
            warp_survivors = cutlass.Int32(0)
            if cutlass.const_expr(num_warps <= 4):
                # Four-warp CTAs split the row in 256-score batches rather
                # than whole 1024-score rounds: a row of a few rounds then
                # spreads over every warp instead of filling one warp's
                # 128-entry list, whose overflow would send the row to the
                # single-warp exact descent over the staged row. A row of one
                # batch (at most 8 words) goes to warp 0 either way and keeps
                # the round pass.
                if words <= cutlass.Int32(8):
                    one_round_end = cutlass.Int32(0)
                    if warp == cutlass.Int32(0):
                        one_round_end = cutlass.Int32(1)
                    warp_survivors = self._filter_compact_range(
                        sRow, sWarpList, threshold, eligible, lane,
                        cutlass.Int32(0), one_round_end,
                    )
                else:
                    batches = (words + cutlass.Int32(7)) // cutlass.Int32(8)
                    per_warp = (batches + cutlass.Int32(num_warps - 1)) // cutlass.Int32(
                        num_warps
                    )
                    word_begin = warp * per_warp * cutlass.Int32(8)
                    word_end = word_begin + per_warp * cutlass.Int32(8)
                    if word_end > words:
                        word_end = words
                    if word_begin > word_end:
                        word_begin = word_end
                    warp_survivors = self._filter_compact_words(
                        sRow, sWarpList, threshold, eligible, lane, word_begin, word_end
                    )
            else:
                rounds = (words + cutlass.Int32(31)) // cutlass.Int32(32)
                per_warp = (rounds + cutlass.Int32(num_warps - 1)) // cutlass.Int32(
                    num_warps
                )
                round_begin = warp * per_warp
                round_end = round_begin + per_warp
                if round_end > rounds:
                    round_end = rounds
                warp_survivors = self._filter_compact_range(
                    sRow, sWarpList, threshold, eligible, lane, round_begin, round_end
                )
            if lane == cutlass.Int32(0):
                sWarpCount[warp] = warp_survivors
            cute.arch.sync_threads()

            # 3. every warp stores its survivors' exact keys at its offset of
            #    the ascending list and bins them above t_key.
            survivors = cutlass.Int32(0)
            list_base = cutlass.Int32(0)
            # Every warp list must also have kept all of its survivors.
            max_warp_count = cutlass.Int32(0)
            for w in cutlass.range_constexpr(num_warps):
                warp_count = sWarpCount[w]
                if cutlass.Int32(w) < warp:
                    list_base = list_base + warp_count
                survivors = survivors + warp_count
                if warp_count > max_warp_count:
                    max_warp_count = warp_count
            use_list = survivors <= cutlass.Int32(
                capacity
            ) and max_warp_count <= cutlass.Int32(warp_capacity)
            if use_list:
                for s in range(lane, warp_survivors, 32):
                    block_id = sWarpList[s]
                    pos = list_base + s
                    sIdx[pos] = block_id
                    key = self._key_of(sRow, cutlass.Int32(block_id))
                    sKeys[pos] = key
                    _hist_add(sHist, self._log_bin(key - t_key))
            cute.arch.sync_threads()

            # 4. exact cutoff and ordered emit: every warp for a listed row
            #    with ``cta_resolve``, otherwise warp 0.
            if cutlass.const_expr(self.cta_resolve):
                if use_list:
                    self._resolve_emit_list_cta(
                        survivors,
                        t_key,
                        sKeys,
                        sIdx,
                        sHist,
                        sMemKey,
                        sMemIdx,
                        sMemCount,
                        sWarpCount,
                        mTopkIdx,
                        mTopkLength,
                        q_global,
                        eligible,
                        tidx,
                        warp,
                        lane,
                    )
                elif warp == cutlass.Int32(0):
                    self._resolve_and_store(
                        False,
                        eligible,
                        t_key,
                        kmax,
                        sRow,
                        sKeys,
                        sIdx,
                        sHist,
                        mTopkIdx,
                        mTopkLength,
                        q_global,
                        eligible,
                        lane,
                    )
            elif warp == cutlass.Int32(0):
                if use_list:
                    vstar, id_cut = self._resolve_list(
                        survivors,
                        t_key,
                        sKeys,
                        sIdx,
                        sHist,
                        sMemKey,
                        sMemIdx,
                        lane,
                    )
                    self._emit_list(
                        survivors,
                        vstar,
                        id_cut,
                        sKeys,
                        sIdx,
                        mTopkIdx,
                        mTopkLength,
                        q_global,
                        eligible,
                        lane,
                    )
                else:
                    self._resolve_and_store(
                        False,
                        eligible,
                        t_key,
                        kmax,
                        sRow,
                        sKeys,
                        sIdx,
                        sHist,
                        mTopkIdx,
                        mTopkLength,
                        q_global,
                        eligible,
                        lane,
                    )
        # Rows of at most TopK visible blocks take every block (no staging).
        if short_row:
            if warp == cutlass.Int32(0):
                _store_short_row(
                    mTopkIdx, mTopkLength, q_global, visible_blocks, lane, self.topk
                )


# Few-row selector: keys per thread, adaptive-histogram bins per level and the
# level count that resolves any 32-bit key range (10 bits per level).
FEW_ROW_KEYS_PER_THREAD = 16
FEW_ROW_BINS = 1024
FEW_ROW_LEVELS = 4
FEW_ROW_MAX_THREADS = 1024
# A threshold bin holding at most this many keys is ranked exactly by one
# warp-wide pass instead of narrowing it with further histogram levels.
FEW_ROW_RANK_CAPACITY = 32
# Variants of at most this many keys per thread derive every bitmap word's
# output offset from per-word winner counts (one barrier, warp reductions)
# instead of a CTA scan of the bitmap.
FEW_ROW_COUNT_EMIT_KEYS = 4
# Resident 128-thread few-row CTAs per SM in many-row launches (their
# ``min_blocks_per_mp``), and the rows per SM (one and a half waves of those
# CTAs) up to which the 12- and 16-key variants keep the 4096-tier launch
# instead of the single-warp staged-row CTAs.
FEW_ROW_BULK_CTAS_PER_SM = 8
FEW_ROW_WIDE_KEY_ROWS_PER_SM = FEW_ROW_BULK_CTAS_PER_SM * 3 // 2
# Few-row launches of at most this many rows (one eight-query score panel)
# release their PDL dependents at entry when ``early_dependents`` is set.
FEW_ROW_EARLY_DEPENDENT_ROWS = 8


@cutlass.dsl_user_op
def _load_global_b32_if(
    address: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Load one 32-bit word when ``valid`` is nonzero, else return zero."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [address.ir_value(loc=loc, ip=ip), valid.ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $2, 0;\n\tmov.b32 $0, 0;\n\t"
            "@p ld.global.b32 $0, [$1];\n\t}",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _store_global_b32(
    address: cutlass.Int64,
    value: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Store one 32-bit word to global memory."""

    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _shfl_bfly_u32(
    value: cutlass.Uint32,
    offset: cutlass.Constexpr[int],
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Full-warp butterfly shuffle of a 32-bit word."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [value.ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _warp_sum_s32(
    value: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Full-warp integer sum (``redux.sync.add``)."""

    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [value.ir_value(loc=loc, ip=ip)],
            "redux.sync.add.s32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _warp_min_u32(
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Full-warp unsigned minimum (``redux.sync.min``)."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.min.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _warp_max_u32(
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Uint32:
    """Full-warp unsigned maximum (``redux.sync.max``)."""

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cutlass.dsl_user_op
def _shared_min_u32(
    pointer,
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Atomically lower a shared word to ``value`` (unsigned minimum)."""

    address = cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.min.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cutlass.dsl_user_op
def _shared_or_b32(
    pointer,
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Atomically OR ``value`` into a shared word."""

    address = cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.or.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _FewRowSelector:
    """One CTA per query row with the row's order keys held in registers.

    For launches with few query rows the selection latency of each row is the
    whole TopK cost, so one CTA of up to 1024 threads owns a row and every stage
    is a short chain of CTA barriers:

    1. load: thread ``t`` holds keys ``t + threads * j`` (1 to 32 per thread,
       by the variant's CTA width and key slots) of the eligible blocks
       ``[0, V - 1)``; ineligible slots hold key 0, below every score's order
       key.
    2. bound: the minimum over 128 disjoint thread groups of the group maxima
       is a lower bound of the 127th largest key (every group holds a key at
       or above it); a row with an empty group uses its minimum key instead.
    3. exact threshold: an adaptive histogram of ``FEW_ROW_BINS`` bins over
       the remaining key range [lo, hi] finds the bin of the 127th largest key.
       A bin whose members are all needed ends the search (every key at or
       above its lower edge is selected); otherwise the search narrows to the
       bin (10 bits per level) until it isolates one exact key value, whose
       ties keep their lowest block ids (one ordered bitmap scan). A bin of
       at most ``FEW_ROW_RANK_CAPACITY`` keys is instead gathered and ranked
       exactly by (key descending, block id ascending) in every warp.
    4. emit: the selection is a ballot bitmap in ascending block order; one
       CTA scan writes the 127 winners ascending, then the frontier block.

    Everything is exact and order-independent (integer counts only), so the
    result is deterministic run to run.
    """

    def __init__(
        self,
        *,
        topk: int,
        block_size: int,
        max_kv_blocks: int,
        use_pdl: bool,
        threads: int = 0,
        min_blocks_per_mp: int = 1,
        keys_per_thread: int = 0,
        early_dependents: bool = False,
        live_keys: tuple = (),
        release_at_entry: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.need = topk - init_blocks - local_blocks
        self.block_size = block_size
        self.max_kv_blocks = max_kv_blocks
        self.use_pdl = use_pdl
        # ``early_dependents``: launches of at most FEW_ROW_EARLY_DEPENDENT_ROWS
        # rows release their PDL dependents before the grid wait instead of
        # after it, so the next kernel's CTAs launch and run their prologue
        # while this grid still waits for the scores. The dependents' own
        # grid wait still covers this whole grid.
        self.early_dependents = early_dependents
        # ``release_at_entry``: the host launches this variant only for
        # launches of at most FEW_ROW_EARLY_DEPENDENT_ROWS rows; it releases
        # the PDL dependents with its first instruction (no grid-shape test,
        # load, row test or shared-memory setup ahead of it).
        self.release_at_entry = release_at_entry
        # ``threads`` (0: the tier's default) sets the CTA width; each thread
        # then holds max_kv_blocks / threads keys (8 to 32), and the emit
        # scan keeps one 32-block bitmap word per thread at most.
        # ``keys_per_thread`` (0: that default) sizes a narrower variant for
        # launches whose score-row stride is at most threads * keys_per_thread.
        if threads == 0:
            threads = max(256, max_kv_blocks // FEW_ROW_KEYS_PER_THREAD)
        self.threads = threads
        if keys_per_thread == 0:
            keys_per_thread = max(8, max_kv_blocks // self.threads)
        self.keys_per_thread = keys_per_thread
        self.min_blocks_per_mp = min_blocks_per_mp
        if (
            self.threads > FEW_ROW_MAX_THREADS
            or self.threads % 128 != 0
            or self.keys_per_thread > 32
            or self.threads * self.keys_per_thread < max_kv_blocks
        ):
            raise ValueError("few-row selector tier exceeds one CTA's registers")
        self.num_warps = self.threads // 32
        # 128 bound groups of consecutive lanes.
        self.group_lanes = self.threads // 128
        self.bins_per_thread = FEW_ROW_BINS // self.threads
        self.bitmap_words = self.threads * self.keys_per_thread // 32
        # ``live_keys``: ascending narrower key-slot counts (at most three,
        # each below ``keys_per_thread``) compiled as extra pass widths; a row
        # whose eligible blocks fit ``k * threads`` runs the narrowest such
        # width ``k`` (the bitmap and emit scans shrink with it).
        live_keys = tuple(int(k) for k in live_keys)
        if (
            len(live_keys) > 3
            or any(k < 1 or k >= self.keys_per_thread for k in live_keys)
            or list(live_keys) != sorted(set(live_keys))
        ):
            raise ValueError("live_keys must be at most three ascending slot counts")
        self.live_keys = live_keys

    @staticmethod
    def supports(max_kv_blocks: int) -> bool:
        return max_kv_blocks <= FEW_ROW_MAX_THREADS * FEW_ROW_KEYS_PER_THREAD

    @cute.jit
    def _order_key(self, bits: cutlass.Uint32) -> cutlass.Uint32:
        # Same map as the radix CTA: non-negative -> bits | 0x80000000,
        # negative -> -bits (so -0.0 ties +0.0); every float maps above 0.
        sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Int32(31))
        return (bits + sign_fill) ^ (sign_fill | cutlass.Uint32(0x80000000))

    @cute.jit
    def _cta_exclusive_scan(
        self,
        value: cutlass.Int32,
        sScan: cute.Tensor,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """CTA exclusive prefix of ``value`` in thread order (one barrier)."""

        inclusive = _warp_scan_inclusive(value, lane, 32)
        if lane == cutlass.Int32(31):
            sScan[warp] = inclusive
        cute.arch.sync_threads()
        prior = cutlass.Int32(0)
        if lane < warp:
            prior = sScan[lane]
        return _warp_sum_s32(prior) + inclusive - value

    @cute.jit
    def _select_live(
        self,
        tidx: cutlass.Int32,
        sHist: cute.Tensor,
        sBitmap: cute.Tensor,
        sRed: cute.Tensor,
        sScan: cute.Tensor,
        sPub: cute.Tensor,
        sCandKey: cute.Tensor,
        sCandId: cute.Tensor,
        sCandCount: cute.Tensor,
        row_address: cutlass.Int64,
        n_elig: cutlass.Int32,
        frontier: cutlass.Int32,
        q_global: cutlass.Int32,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
    ):
        """``_select_ranked`` at the narrowest compiled pass width holding the
        row's eligible blocks (``live_keys``), as in ``kernel``; the
        CTA-uniform slot count keeps every barrier uniform."""

        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        threads = cutlass.const_expr(self.threads)
        n_keys = cutlass.const_expr(self.keys_per_thread)
        live_keys = self.live_keys
        live = (n_elig + cutlass.Int32(threads - 1)) // cutlass.Int32(threads)
        if cutlass.const_expr(len(live_keys) == 3):
            if live <= cutlass.Int32(live_keys[0]):
                self._select_ranked(
                    live_keys[0], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            elif live <= cutlass.Int32(live_keys[1]):
                self._select_ranked(
                    live_keys[1], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            elif live <= cutlass.Int32(live_keys[2]):
                self._select_ranked(
                    live_keys[2], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            else:
                self._select_ranked(
                    n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
        elif cutlass.const_expr(len(live_keys) == 2):
            if live <= cutlass.Int32(live_keys[0]):
                self._select_ranked(
                    live_keys[0], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            elif live <= cutlass.Int32(live_keys[1]):
                self._select_ranked(
                    live_keys[1], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            else:
                self._select_ranked(
                    n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
        elif cutlass.const_expr(len(live_keys) == 1):
            if live <= cutlass.Int32(live_keys[0]):
                self._select_ranked(
                    live_keys[0], tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
            else:
                self._select_ranked(
                    n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                    sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                    n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                )
        else:
            self._select_ranked(
                n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                n_elig, frontier, q_global, mTopkIdx, mTopkLength,
            )

    @cute.jit
    def _select_ranked(
        self,
        n_keys: cutlass.Constexpr[int],
        tidx: cutlass.Int32,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
        sHist: cute.Tensor,
        sBitmap: cute.Tensor,
        sRed: cute.Tensor,
        sScan: cute.Tensor,
        sPub: cute.Tensor,
        sCandKey: cute.Tensor,
        sCandId: cute.Tensor,
        sCandCount: cute.Tensor,
        row_address: cutlass.Int64,
        n_elig: cutlass.Int32,
        frontier: cutlass.Int32,
        q_global: cutlass.Int32,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
    ):
        """Select one ranked row over the first ``n_keys`` key slots per thread.

        Every eligible block of the row lies in those slots (block ``b`` is
        slot ``b // threads`` of thread ``b % threads``); later slots hold no
        eligible block, so leaving them out changes no count, bound or
        winner, only the per-key passes' length.
        """

        threads = cutlass.const_expr(self.threads)
        num_warps = cutlass.const_expr(self.num_warps)
        n_bins = cutlass.const_expr(FEW_ROW_BINS)
        bitmap_words = cutlass.const_expr(threads * n_keys // 32)
        # ---- 1. load the eligible keys (ineligible slots read as key 0).
        rKeys = cute.make_rmem_tensor((n_keys,), cutlass.Uint32)
        for j in cutlass.range_constexpr(n_keys):
            block_id = tidx + cutlass.Int32(j * threads)
            valid = cutlass.Int32(0)
            if block_id < n_elig:
                valid = cutlass.Int32(1)
            bits = _load_global_b32_if(
                row_address + cutlass.Int64(block_id) * cutlass.Int64(4),
                valid,
            )
            rKeys[j] = bits
        thread_max = cutlass.Uint32(0)
        thread_min = cutlass.Uint32(0xFFFFFFFF)
        for j in cutlass.range_constexpr(n_keys):
            block_id = tidx + cutlass.Int32(j * threads)
            key = cutlass.Uint32(0)
            if block_id < n_elig:
                key = self._order_key(rKeys[j])
                if key < thread_min:
                    thread_min = key
                if key > thread_max:
                    thread_max = key
            rKeys[j] = key

        # ---- 2. bound: min over 128 lane groups of the group maxima.
        group_max = thread_max
        for step in cutlass.range_constexpr(
            int(self.group_lanes).bit_length() - 1
        ):
            other = _shfl_bfly_u32(group_max, 1 << step)
            if other > group_max:
                group_max = other
        warp_bound = cute.arch.warp_redux_sync(group_max, "umin")
        warp_max = cute.arch.warp_redux_sync(thread_max, "umax")
        warp_min = cute.arch.warp_redux_sync(thread_min, "umin")
        if lane == cutlass.Int32(0):
            sRed[warp] = cutlass.Uint32(warp_bound)
            sRed[num_warps + warp] = cutlass.Uint32(warp_max)
            sRed[2 * num_warps + warp] = cutlass.Uint32(warp_min)
        cute.arch.sync_threads()
        lane_bound = cutlass.Uint32(0xFFFFFFFF)
        lane_max = cutlass.Uint32(0)
        lane_min = cutlass.Uint32(0xFFFFFFFF)
        if lane < cutlass.Int32(num_warps):
            lane_bound = sRed[lane]
            lane_max = sRed[num_warps + lane]
            lane_min = sRed[2 * num_warps + lane]
        bound = cutlass.Uint32(cute.arch.warp_redux_sync(lane_bound, "umin"))
        row_max = cutlass.Uint32(cute.arch.warp_redux_sync(lane_max, "umax"))
        row_min = cutlass.Uint32(cute.arch.warp_redux_sync(lane_min, "umin"))
        # An empty group (bound 0) leaves the plain key minimum.
        lo = bound
        if row_min > lo:
            lo = row_min
        hi = row_max

        # ---- 3. exact threshold by adaptive histogram levels.
        # Keys >= ``sel`` are selected; in tie mode keys == ``sel`` keep
        # only the ``tie_need`` lowest block ids.
        sel = cutlass.Uint32(1)
        done = cutlass.Int32(0)
        tie = cutlass.Int32(0)
        tie_need = cutlass.Int32(0)
        # Keys equal to ``sel`` are taken up to block id ``cut_id``; without
        # a cutoff every key equal to ``sel`` is taken.
        cut_id = cutlass.Int32(0x7FFFFFFF)
        need = cutlass.Int32(self.need)
        rCounts = cute.make_rmem_tensor((self.bins_per_thread,), cutlass.Int32)
        for level in cutlass.range_constexpr(FEW_ROW_LEVELS):
            if done == cutlass.Int32(0):
                span = hi - lo
                span_bits = cutlass.Int32(32) - cutlass.Int32(
                    cute.arch.clz(span)
                )
                shift = cutlass.Int32(0)
                if span_bits > cutlass.Int32(10):
                    shift = span_bits - cutlass.Int32(10)
                hist_base = cutlass.const_expr(level * FEW_ROW_BINS)
                for j in cutlass.range_constexpr(n_keys):
                    key = rKeys[j]
                    if key >= lo and key <= hi:
                        bin_idx = cutlass.Int32(
                            (key - lo) >> cutlass.Uint32(shift)
                        )
                        cute.arch.atomic_add(
                            (sHist.iterator + (hist_base + bin_idx)).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                cute.arch.sync_threads()
                # Thread t owns bins in descending order, so the CTA scan
                # counts keys from the top of the range down.
                local = cutlass.Int32(0)
                for i in cutlass.range_constexpr(self.bins_per_thread):
                    bin_idx = cutlass.Int32(n_bins - 1) - (
                        tidx * cutlass.Int32(self.bins_per_thread)
                        + cutlass.Int32(i)
                    )
                    count = sHist[hist_base + bin_idx]
                    rCounts[i] = count
                    local = local + count
                exclusive = self._cta_exclusive_scan(local, sScan, warp, lane)
                if exclusive < need and exclusive + local >= need:
                    running = exclusive
                    for i in cutlass.range_constexpr(self.bins_per_thread):
                        count = rCounts[i]
                        if running < need and running + count >= need:
                            sPub[0] = cutlass.Int32(n_bins - 1) - (
                                tidx * cutlass.Int32(self.bins_per_thread)
                                + cutlass.Int32(i)
                            )
                            sPub[1] = running
                            sPub[2] = count
                        running = running + count
                cute.arch.sync_threads()
                found_bin = sPub[0]
                found_above = sPub[1]
                found_count = sPub[2]
                need_rem = need - found_above
                bin_lo = lo + (
                    cutlass.Uint32(found_bin) << cutlass.Uint32(shift)
                )
                if found_count == need_rem:
                    sel = bin_lo
                    done = cutlass.Int32(1)
                elif found_count <= cutlass.Int32(FEW_ROW_RANK_CAPACITY):
                    # Gather the bin's keys (any order), then every warp
                    # ranks them by (key descending, block id ascending)
                    # and takes the need_rem-th as the exact cutoff:
                    # keys above it, or equal with a block id at or below
                    # it, are selected.
                    width = (
                        cutlass.Uint32(1) << cutlass.Uint32(shift)
                    ) - cutlass.Uint32(1)
                    bin_hi = hi
                    if hi - bin_lo > width:
                        bin_hi = bin_lo + width
                    for j in cutlass.range_constexpr(n_keys):
                        key = rKeys[j]
                        if key >= bin_lo and key <= bin_hi:
                            slot = cute.arch.atomic_add(
                                (sCandCount.iterator + 0).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            sCandKey[slot] = key
                            sCandId[slot] = tidx + cutlass.Int32(j * threads)
                    cute.arch.sync_threads()
                    cand_key = cutlass.Uint32(0)
                    cand_id = cutlass.Int32(0x7FFFFFFF)
                    if lane < found_count:
                        cand_key = sCandKey[lane]
                        cand_id = sCandId[lane]
                    rank = cutlass.Int32(0)
                    for c in cutlass.range(found_count, unroll=1):
                        other_key = sCandKey[c]
                        other_id = sCandId[c]
                        if other_key > cand_key or (
                            other_key == cand_key and other_id < cand_id
                        ):
                            rank = rank + cutlass.Int32(1)
                    is_cut = lane < found_count and (
                        rank == need_rem - cutlass.Int32(1)
                    )
                    cut_bits = cutlass.Uint32(
                        cute.arch.vote_ballot_sync(is_cut)
                    )
                    cut_slot = cutlass.Int32(
                        cute.arch.bfind(
                            cut_bits & (cutlass.Uint32(0) - cut_bits)
                        )
                    )
                    sel = sCandKey[cut_slot]
                    cut_id = sCandId[cut_slot]
                    done = cutlass.Int32(1)
                elif shift == cutlass.Int32(0):
                    sel = bin_lo
                    tie = cutlass.Int32(1)
                    tie_need = need_rem
                    done = cutlass.Int32(1)
                else:
                    width = (
                        cutlass.Uint32(1) << cutlass.Uint32(shift)
                    ) - cutlass.Uint32(1)
                    if hi - bin_lo > width:
                        hi = bin_lo + width
                    lo = bin_lo
                    need = need_rem

        # Exact ties at ``sel``: the tie_need-th lowest tied block id.
        if tie != cutlass.Int32(0):
            for j in cutlass.range_constexpr(n_keys):
                is_tie = rKeys[j] == sel
                tie_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_tie))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = tie_bits
            cute.arch.sync_threads()
            word_bits = cutlass.Uint32(0)
            if tidx < cutlass.Int32(bitmap_words):
                word_bits = sBitmap[tidx]
            word_count = cutlass.Int32(cute.arch.popc(word_bits))
            word_before = self._cta_exclusive_scan(
                word_count, sScan, warp, lane
            )
            if word_before < tie_need and word_before + word_count >= tie_need:
                bit_pos = cutlass.Int32(
                    _find_nth_set_bit(word_bits, tie_need - word_before)
                )
                sPub[3] = tidx * cutlass.Int32(32) + bit_pos
            cute.arch.sync_threads()
            cut_id = sPub[3]

        # ---- 4. ordered emit of the selection bitmap.
        out_row = _global_address(mTopkIdx.iterator) + cutlass.Int64(
            q_global
        ) * cutlass.Int64(self.topk * 4)
        if cutlass.const_expr(n_keys <= FEW_ROW_COUNT_EMIT_KEYS):
            # Bitmap word ``warp + j * num_warps`` holds blocks
            # [32 * word, 32 * word + 32): each warp publishes the winner
            # count of each of its words, and after one barrier every
            # warp sums, per key slot, the counts of all lower slots and
            # of the lower warps of its own slot (two warp reductions per
            # slot). Every selected key then writes its own slot: the
            # same ascending positions as a CTA scan of the bitmap.
            for j in cutlass.range_constexpr(n_keys):
                key = rKeys[j]
                block_id = tidx + cutlass.Int32(j * threads)
                # Without ties ``cut_id`` admits every key equal to ``sel``.
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = (
                        cutlass.Uint32(cute.arch.popc(sel_bits))
                    )
            cute.arch.sync_threads()
            lanes_below = (
                cutlass.Uint32(1) << cutlass.Uint32(lane)
            ) - cutlass.Uint32(1)
            slot_base = cutlass.Int32(self.init_blocks)
            for j in cutlass.range_constexpr(n_keys):
                word_count = cutlass.Int32(0)
                if lane < cutlass.Int32(num_warps):
                    word_count = cutlass.Int32(
                        sBitmap[lane + cutlass.Int32(j * num_warps)]
                    )
                lower_count = cutlass.Int32(0)
                if lane < warp:
                    lower_count = word_count
                slot_total = _warp_sum_s32(word_count)
                slot_lower = _warp_sum_s32(lower_count)
                key = rKeys[j]
                block_id = tidx + cutlass.Int32(j * threads)
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if take:
                    slot = (
                        slot_base
                        + slot_lower
                        + cutlass.Int32(cute.arch.popc(sel_bits & lanes_below))
                    )
                    _store_global_b32(
                        out_row + cutlass.Int64(slot) * cutlass.Int64(4),
                        block_id,
                    )
                slot_base = slot_base + slot_total
        else:
            for j in cutlass.range_constexpr(n_keys):
                key = rKeys[j]
                block_id = tidx + cutlass.Int32(j * threads)
                # Without ties ``cut_id`` admits every key equal to ``sel``.
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = sel_bits
            cute.arch.sync_threads()
            word_bits = cutlass.Uint32(0)
            if tidx < cutlass.Int32(bitmap_words):
                word_bits = sBitmap[tidx]
            word_count = cutlass.Int32(cute.arch.popc(word_bits))
            pos = self._cta_exclusive_scan(word_count, sScan, warp, lane) + cutlass.Int32(
                self.init_blocks
            )
            # Long rows leave few winners per word: each word's owner
            # writes its set bits in ascending order.
            while word_bits != cutlass.Uint32(0):
                lowest = word_bits & (cutlass.Uint32(0) - word_bits)
                bit_idx = cutlass.Int32(cute.arch.bfind(lowest))
                _store_global_b32(
                    out_row + cutlass.Int64(pos) * cutlass.Int64(4),
                    tidx * cutlass.Int32(32) + bit_idx,
                )
                pos = pos + cutlass.Int32(1)
                word_bits = word_bits ^ lowest
        if tidx == cutlass.Int32(0):
            _store_global_b32(
                out_row + cutlass.Int64(self.topk - 1) * cutlass.Int64(4),
                frontier,
            )
            mTopkLength[q_global] = cutlass.Int32(self.topk)
        if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
            if warp == cutlass.Int32(0):
                _store_forced_global(
                    out_row, frontier, lane, self.topk, self.init_blocks, self.local_blocks
                )

    @cute.jit
    def launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
        ).launch(
            grid=(max_seqlen_q, batch, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
    ):
        if cutlass.const_expr(self.use_pdl and self.release_at_entry):
            # A launch of at most FEW_ROW_EARLY_DEPENDENT_ROWS rows releases
            # the dependents with its first instruction, so the next kernel
            # launches and sets up while this grid waits for the scores. The
            # dependents' own grid wait still covers this whole grid.
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        q_local, batch_idx, _ = cute.arch.block_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        threads = cutlass.const_expr(self.threads)
        num_warps = cutlass.const_expr(self.num_warps)
        n_keys = cutlass.const_expr(self.keys_per_thread)
        n_bins = cutlass.const_expr(FEW_ROW_BINS)

        # ``early_dependents`` launches of at most FEW_ROW_EARLY_DEPENDENT_ROWS
        # rows release the dependents at entry, ahead of the row-table load:
        # the test reads only the grid shape, so no instruction before the
        # release waits for that load.
        entry_release = cutlass.Int32(0)
        if cutlass.const_expr(
            self.use_pdl and self.early_dependents and not self.release_at_entry
        ):
            grid_rows, grid_batch, _ = cute.arch.grid_dim()
            launch_rows = cutlass.Int32(grid_rows) * cutlass.Int32(grid_batch)
            if launch_rows <= cutlass.Int32(FEW_ROW_EARLY_DEPENDENT_ROWS):
                entry_release = cutlass.Int32(1)
                cute.arch.griddepcontrol_launch_dependents()

        smem = SmemAllocator()
        sHist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((FEW_ROW_LEVELS * FEW_ROW_BINS,)),
            byte_alignment=128,
        )
        sBitmap = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((self.bitmap_words,)),
            byte_alignment=128,
        )
        sRed = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((3 * num_warps,)),
            byte_alignment=16,
        )
        sScan = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((num_warps,)),
            byte_alignment=16,
        )
        sPub = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )
        # Keys and block ids of a small threshold bin, ranked exactly by one
        # pass per warp instead of further histogram levels.
        sCandKey = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
            byte_alignment=16,
        )
        sCandId = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
            byte_alignment=16,
        )
        sCandCount = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )

        # Every level owns a zeroed histogram; the bound barrier publishes it.
        for i in cutlass.range_constexpr(FEW_ROW_LEVELS * FEW_ROW_BINS // threads):
            sHist[tidx + cutlass.Int32(i * threads)] = cutlass.Int32(0)
        if tidx == cutlass.Int32(0):
            sCandCount[0] = cutlass.Int32(0)

        q_start, seq_q, seq_k = _request_rows(
            mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
        )
        row_valid = q_local < seq_q
        # The row's bounds resolve ahead of the validity test and the grid wait.
        visible_blocks = _row_visible_blocks(
            mRowVisibleBlocks, q_start, seq_q, seq_k, q_local, self.block_size
        )
        # Blocks [0, frontier) are ranked; the frontier is forced.
        frontier = visible_blocks - cutlass.Int32(1)
        n_elig = frontier
        q_global = q_start + q_local
        row_address = _global_address(mTopkScore[(q_global, None)].iterator)
        if row_valid:
            if cutlass.const_expr(self.use_pdl and self.release_at_entry):
                cute.arch.griddepcontrol_wait()
            elif cutlass.const_expr(self.use_pdl):
                if entry_release != cutlass.Int32(0):
                    cute.arch.griddepcontrol_wait()
                else:
                    # A row of at most TopK visible blocks reads no score, so
                    # its CTA releases the dependents before the grid wait; the
                    # dependents launch once every CTA has released them, so a
                    # launch with any ranked row keeps the release after the
                    # wait.
                    early = cutlass.Int32(0)
                    if visible_blocks <= cutlass.Int32(self.topk):
                        early = cutlass.Int32(1)
                    if early != cutlass.Int32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                    cute.arch.griddepcontrol_wait()
                    if early == cutlass.Int32(0):
                        # Every consumer of the TopK waits for this grid before
                        # reading it, so it may launch and set up now.
                        cute.arch.griddepcontrol_launch_dependents()
            if visible_blocks > cutlass.Int32(self.topk):
                # Key slots per thread that hold an eligible block: the
                # CTA-uniform count picks the narrowest compiled pass width
                # (``live_keys``), so rows far shorter than the score-row
                # stride skip the per-key work of their empty slots.
                live = (n_elig + cutlass.Int32(threads - 1)) // cutlass.Int32(threads)
                live_keys = self.live_keys
                if cutlass.const_expr(len(live_keys) == 3):
                    if live <= cutlass.Int32(live_keys[0]):
                        self._select_ranked(
                            live_keys[0], tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                    elif live <= cutlass.Int32(live_keys[1]):
                        self._select_ranked(
                            live_keys[1], tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                    elif live <= cutlass.Int32(live_keys[2]):
                        self._select_ranked(
                            live_keys[2], tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                    else:
                        self._select_ranked(
                            n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                elif cutlass.const_expr(len(live_keys) == 2):
                    if live <= cutlass.Int32(live_keys[0]):
                        self._select_ranked(
                            live_keys[0], tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                    elif live <= cutlass.Int32(live_keys[1]):
                        self._select_ranked(
                            live_keys[1], tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                    else:
                        self._select_ranked(
                            n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                            sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                            n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                        )
                else:
                    self._select_ranked(
                        n_keys, tidx, warp, lane, sHist, sBitmap, sRed,
                        sScan, sPub, sCandKey, sCandId, sCandCount, row_address,
                        n_elig, frontier, q_global, mTopkIdx, mTopkLength,
                    )
            else:
                # Rows of at most TopK visible blocks take every block (no loads).
                if warp == cutlass.Int32(0):
                    _store_short_row(
                        mTopkIdx, mTopkLength, q_global, visible_blocks, lane, self.topk
                    )


class _SingleWidthFewRowSelector:
    """One CTA per query row with the row's order keys held in registers.

    For launches with few query rows the selection latency of each row is the
    whole TopK cost, so one CTA of up to 1024 threads owns a row and every stage
    is a short chain of CTA barriers:

    1. load: thread ``t`` holds keys ``t + threads * j`` (1 to 32 per thread,
       by the variant's CTA width and key slots) of the eligible blocks
       ``[0, V - 1)``; ineligible slots hold key 0, below every score's order
       key.
    2. bound: the minimum over 128 disjoint thread groups of the group maxima
       is a lower bound of the 127th largest key (every group holds a key at
       or above it); a row with an empty group uses its minimum key instead.
    3. exact threshold: an adaptive histogram of ``FEW_ROW_BINS`` bins over
       the remaining key range [lo, hi] finds the bin of the 127th largest key.
       A bin whose members are all needed ends the search (every key at or
       above its lower edge is selected); otherwise the search narrows to the
       bin (10 bits per level) until it isolates one exact key value, whose
       ties keep their lowest block ids (one ordered bitmap scan). A bin of
       at most ``FEW_ROW_RANK_CAPACITY`` keys is instead gathered and ranked
       exactly by (key descending, block id ascending) in every warp.
    4. emit: the selection is a ballot bitmap in ascending block order; one
       CTA scan writes the 127 winners ascending, then the frontier block.

    Everything is exact and order-independent (integer counts only), so the
    result is deterministic run to run.
    """

    def __init__(
        self,
        *,
        topk: int,
        block_size: int,
        max_kv_blocks: int,
        use_pdl: bool,
        threads: int = 0,
        min_blocks_per_mp: int = 1,
        keys_per_thread: int = 0,
        early_dependents: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.need = topk - init_blocks - local_blocks
        self.block_size = block_size
        self.max_kv_blocks = max_kv_blocks
        self.use_pdl = use_pdl
        # ``early_dependents``: launches of at most FEW_ROW_EARLY_DEPENDENT_ROWS
        # rows release their PDL dependents before the grid wait instead of
        # after it, so the next kernel's CTAs launch and run their prologue
        # while this grid still waits for the scores. The dependents' own
        # grid wait still covers this whole grid.
        self.early_dependents = early_dependents
        # ``threads`` (0: the tier's default) sets the CTA width; each thread
        # then holds max_kv_blocks / threads keys (8 to 32), and the emit
        # scan keeps one 32-block bitmap word per thread at most.
        # ``keys_per_thread`` (0: that default) sizes a narrower variant for
        # launches whose score-row stride is at most threads * keys_per_thread.
        if threads == 0:
            threads = max(256, max_kv_blocks // FEW_ROW_KEYS_PER_THREAD)
        self.threads = threads
        if keys_per_thread == 0:
            keys_per_thread = max(8, max_kv_blocks // self.threads)
        self.keys_per_thread = keys_per_thread
        self.min_blocks_per_mp = min_blocks_per_mp
        if (
            self.threads > FEW_ROW_MAX_THREADS
            or self.threads % 128 != 0
            or self.keys_per_thread > 32
            or self.threads * self.keys_per_thread < max_kv_blocks
        ):
            raise ValueError("few-row selector tier exceeds one CTA's registers")
        self.num_warps = self.threads // 32
        # 128 bound groups of consecutive lanes.
        self.group_lanes = self.threads // 128
        self.bins_per_thread = FEW_ROW_BINS // self.threads
        self.bitmap_words = self.threads * self.keys_per_thread // 32

    @staticmethod
    def supports(max_kv_blocks: int) -> bool:
        return max_kv_blocks <= FEW_ROW_MAX_THREADS * FEW_ROW_KEYS_PER_THREAD

    @cute.jit
    def _order_key(self, bits: cutlass.Uint32) -> cutlass.Uint32:
        # Same map as the radix CTA: non-negative -> bits | 0x80000000,
        # negative -> -bits (so -0.0 ties +0.0); every float maps above 0.
        sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Int32(31))
        return (bits + sign_fill) ^ (sign_fill | cutlass.Uint32(0x80000000))

    @cute.jit
    def _cta_exclusive_scan(
        self,
        value: cutlass.Int32,
        sScan: cute.Tensor,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
    ):
        """CTA exclusive prefix of ``value`` in thread order (one barrier)."""

        inclusive = _warp_scan_inclusive(value, lane, 32)
        if lane == cutlass.Int32(31):
            sScan[warp] = inclusive
        cute.arch.sync_threads()
        prior = cutlass.Int32(0)
        if lane < warp:
            prior = sScan[lane]
        return _warp_sum_s32(prior) + inclusive - value

    @cute.jit
    def launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
        ).launch(
            grid=(max_seqlen_q, batch, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        q_local, batch_idx, _ = cute.arch.block_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        threads = cutlass.const_expr(self.threads)
        num_warps = cutlass.const_expr(self.num_warps)
        n_keys = cutlass.const_expr(self.keys_per_thread)
        n_bins = cutlass.const_expr(FEW_ROW_BINS)

        smem = SmemAllocator()
        sHist = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((FEW_ROW_LEVELS * FEW_ROW_BINS,)),
            byte_alignment=128,
        )
        sBitmap = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((self.bitmap_words,)),
            byte_alignment=128,
        )
        sRed = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((3 * num_warps,)),
            byte_alignment=16,
        )
        sScan = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((num_warps,)),
            byte_alignment=16,
        )
        sPub = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )
        # Keys and block ids of a small threshold bin, ranked exactly by one
        # pass per warp instead of further histogram levels.
        sCandKey = smem.allocate_tensor(
            element_type=cutlass.Uint32,
            layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
            byte_alignment=16,
        )
        sCandId = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
            byte_alignment=16,
        )
        sCandCount = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((4,)),
            byte_alignment=16,
        )

        # Every level owns a zeroed histogram; the bound barrier publishes it.
        for i in cutlass.range_constexpr(FEW_ROW_LEVELS * FEW_ROW_BINS // threads):
            sHist[tidx + cutlass.Int32(i * threads)] = cutlass.Int32(0)
        if tidx == cutlass.Int32(0):
            sCandCount[0] = cutlass.Int32(0)

        q_start, seq_q, seq_k = _request_rows(
            mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
        )
        row_valid = q_local < seq_q
        # The row's bounds resolve ahead of the validity test and the grid wait.
        visible_blocks = _row_visible_blocks(
            mRowVisibleBlocks, q_start, seq_q, seq_k, q_local, self.block_size
        )
        # Blocks [0, frontier) are ranked; the frontier is forced.
        frontier = visible_blocks - cutlass.Int32(1)
        n_elig = frontier
        q_global = q_start + q_local
        row_address = _global_address(mTopkScore[(q_global, None)].iterator)
        if row_valid:
            if cutlass.const_expr(self.use_pdl):
                if cutlass.const_expr(self.early_dependents):
                    grid_rows, grid_batch, _ = cute.arch.grid_dim()
                    launch_rows = cutlass.Int32(grid_rows) * cutlass.Int32(grid_batch)
                    if launch_rows <= cutlass.Int32(FEW_ROW_EARLY_DEPENDENT_ROWS):
                        cute.arch.griddepcontrol_launch_dependents()
                    cute.arch.griddepcontrol_wait()
                    if launch_rows > cutlass.Int32(FEW_ROW_EARLY_DEPENDENT_ROWS):
                        cute.arch.griddepcontrol_launch_dependents()
                else:
                    cute.arch.griddepcontrol_wait()
                    # Every consumer of the TopK waits for this grid before
                    # reading it, so it may launch and set up now.
                    cute.arch.griddepcontrol_launch_dependents()
            if visible_blocks > cutlass.Int32(self.topk):
                # ---- 1. load the eligible keys (ineligible slots read as key 0).
                rKeys = cute.make_rmem_tensor((n_keys,), cutlass.Uint32)
                for j in cutlass.range_constexpr(n_keys):
                    block_id = tidx + cutlass.Int32(j * threads)
                    valid = cutlass.Int32(0)
                    if block_id < n_elig:
                        valid = cutlass.Int32(1)
                    bits = _load_global_b32_if(
                        row_address + cutlass.Int64(block_id) * cutlass.Int64(4),
                        valid,
                    )
                    rKeys[j] = bits
                thread_max = cutlass.Uint32(0)
                thread_min = cutlass.Uint32(0xFFFFFFFF)
                for j in cutlass.range_constexpr(n_keys):
                    block_id = tidx + cutlass.Int32(j * threads)
                    key = cutlass.Uint32(0)
                    if block_id < n_elig:
                        key = self._order_key(rKeys[j])
                        if key < thread_min:
                            thread_min = key
                        if key > thread_max:
                            thread_max = key
                    rKeys[j] = key

                # ---- 2. bound: min over 128 lane groups of the group maxima.
                group_max = thread_max
                for step in cutlass.range_constexpr(
                    int(self.group_lanes).bit_length() - 1
                ):
                    other = _shfl_bfly_u32(group_max, 1 << step)
                    if other > group_max:
                        group_max = other
                warp_bound = cute.arch.warp_redux_sync(group_max, "umin")
                warp_max = cute.arch.warp_redux_sync(thread_max, "umax")
                warp_min = cute.arch.warp_redux_sync(thread_min, "umin")
                if lane == cutlass.Int32(0):
                    sRed[warp] = cutlass.Uint32(warp_bound)
                    sRed[num_warps + warp] = cutlass.Uint32(warp_max)
                    sRed[2 * num_warps + warp] = cutlass.Uint32(warp_min)
                cute.arch.sync_threads()
                lane_bound = cutlass.Uint32(0xFFFFFFFF)
                lane_max = cutlass.Uint32(0)
                lane_min = cutlass.Uint32(0xFFFFFFFF)
                if lane < cutlass.Int32(num_warps):
                    lane_bound = sRed[lane]
                    lane_max = sRed[num_warps + lane]
                    lane_min = sRed[2 * num_warps + lane]
                bound = cutlass.Uint32(cute.arch.warp_redux_sync(lane_bound, "umin"))
                row_max = cutlass.Uint32(cute.arch.warp_redux_sync(lane_max, "umax"))
                row_min = cutlass.Uint32(cute.arch.warp_redux_sync(lane_min, "umin"))
                # An empty group (bound 0) leaves the plain key minimum.
                lo = bound
                if row_min > lo:
                    lo = row_min
                hi = row_max

                # ---- 3. exact threshold by adaptive histogram levels.
                # Keys >= ``sel`` are selected; in tie mode keys == ``sel`` keep
                # only the ``tie_need`` lowest block ids.
                sel = cutlass.Uint32(1)
                done = cutlass.Int32(0)
                tie = cutlass.Int32(0)
                tie_need = cutlass.Int32(0)
                # Keys equal to ``sel`` are taken up to block id ``cut_id``; without
                # a cutoff every key equal to ``sel`` is taken.
                cut_id = cutlass.Int32(0x7FFFFFFF)
                need = cutlass.Int32(self.need)
                rCounts = cute.make_rmem_tensor((self.bins_per_thread,), cutlass.Int32)
                for level in cutlass.range_constexpr(FEW_ROW_LEVELS):
                    if done == cutlass.Int32(0):
                        span = hi - lo
                        span_bits = cutlass.Int32(32) - cutlass.Int32(
                            cute.arch.clz(span)
                        )
                        shift = cutlass.Int32(0)
                        if span_bits > cutlass.Int32(10):
                            shift = span_bits - cutlass.Int32(10)
                        hist_base = cutlass.const_expr(level * FEW_ROW_BINS)
                        for j in cutlass.range_constexpr(n_keys):
                            key = rKeys[j]
                            if key >= lo and key <= hi:
                                bin_idx = cutlass.Int32(
                                    (key - lo) >> cutlass.Uint32(shift)
                                )
                                cute.arch.atomic_add(
                                    (sHist.iterator + (hist_base + bin_idx)).llvm_ptr,
                                    cutlass.Int32(1),
                                    sem="relaxed",
                                    scope="cta",
                                )
                        cute.arch.sync_threads()
                        # Thread t owns bins in descending order, so the CTA scan
                        # counts keys from the top of the range down.
                        local = cutlass.Int32(0)
                        for i in cutlass.range_constexpr(self.bins_per_thread):
                            bin_idx = cutlass.Int32(n_bins - 1) - (
                                tidx * cutlass.Int32(self.bins_per_thread)
                                + cutlass.Int32(i)
                            )
                            count = sHist[hist_base + bin_idx]
                            rCounts[i] = count
                            local = local + count
                        exclusive = self._cta_exclusive_scan(local, sScan, warp, lane)
                        if exclusive < need and exclusive + local >= need:
                            running = exclusive
                            for i in cutlass.range_constexpr(self.bins_per_thread):
                                count = rCounts[i]
                                if running < need and running + count >= need:
                                    sPub[0] = cutlass.Int32(n_bins - 1) - (
                                        tidx * cutlass.Int32(self.bins_per_thread)
                                        + cutlass.Int32(i)
                                    )
                                    sPub[1] = running
                                    sPub[2] = count
                                running = running + count
                        cute.arch.sync_threads()
                        found_bin = sPub[0]
                        found_above = sPub[1]
                        found_count = sPub[2]
                        need_rem = need - found_above
                        bin_lo = lo + (
                            cutlass.Uint32(found_bin) << cutlass.Uint32(shift)
                        )
                        if found_count == need_rem:
                            sel = bin_lo
                            done = cutlass.Int32(1)
                        elif found_count <= cutlass.Int32(FEW_ROW_RANK_CAPACITY):
                            # Gather the bin's keys (any order), then every warp
                            # ranks them by (key descending, block id ascending)
                            # and takes the need_rem-th as the exact cutoff:
                            # keys above it, or equal with a block id at or below
                            # it, are selected.
                            width = (
                                cutlass.Uint32(1) << cutlass.Uint32(shift)
                            ) - cutlass.Uint32(1)
                            bin_hi = hi
                            if hi - bin_lo > width:
                                bin_hi = bin_lo + width
                            for j in cutlass.range_constexpr(n_keys):
                                key = rKeys[j]
                                if key >= bin_lo and key <= bin_hi:
                                    slot = cute.arch.atomic_add(
                                        (sCandCount.iterator + 0).llvm_ptr,
                                        cutlass.Int32(1),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    sCandKey[slot] = key
                                    sCandId[slot] = tidx + cutlass.Int32(j * threads)
                            cute.arch.sync_threads()
                            cand_key = cutlass.Uint32(0)
                            cand_id = cutlass.Int32(0x7FFFFFFF)
                            if lane < found_count:
                                cand_key = sCandKey[lane]
                                cand_id = sCandId[lane]
                            rank = cutlass.Int32(0)
                            for c in cutlass.range(found_count, unroll=1):
                                other_key = sCandKey[c]
                                other_id = sCandId[c]
                                if other_key > cand_key or (
                                    other_key == cand_key and other_id < cand_id
                                ):
                                    rank = rank + cutlass.Int32(1)
                            is_cut = lane < found_count and (
                                rank == need_rem - cutlass.Int32(1)
                            )
                            cut_bits = cutlass.Uint32(
                                cute.arch.vote_ballot_sync(is_cut)
                            )
                            cut_slot = cutlass.Int32(
                                cute.arch.bfind(
                                    cut_bits & (cutlass.Uint32(0) - cut_bits)
                                )
                            )
                            sel = sCandKey[cut_slot]
                            cut_id = sCandId[cut_slot]
                            done = cutlass.Int32(1)
                        elif shift == cutlass.Int32(0):
                            sel = bin_lo
                            tie = cutlass.Int32(1)
                            tie_need = need_rem
                            done = cutlass.Int32(1)
                        else:
                            width = (
                                cutlass.Uint32(1) << cutlass.Uint32(shift)
                            ) - cutlass.Uint32(1)
                            if hi - bin_lo > width:
                                hi = bin_lo + width
                            lo = bin_lo
                            need = need_rem

                # Exact ties at ``sel``: the tie_need-th lowest tied block id.
                if tie != cutlass.Int32(0):
                    for j in cutlass.range_constexpr(n_keys):
                        is_tie = rKeys[j] == sel
                        tie_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_tie))
                        if lane == cutlass.Int32(0):
                            sBitmap[warp + cutlass.Int32(j * num_warps)] = tie_bits
                    cute.arch.sync_threads()
                    word_bits = cutlass.Uint32(0)
                    if tidx < cutlass.Int32(self.bitmap_words):
                        word_bits = sBitmap[tidx]
                    word_count = cutlass.Int32(cute.arch.popc(word_bits))
                    word_before = self._cta_exclusive_scan(
                        word_count, sScan, warp, lane
                    )
                    if word_before < tie_need and word_before + word_count >= tie_need:
                        bit_pos = cutlass.Int32(
                            _find_nth_set_bit(word_bits, tie_need - word_before)
                        )
                        sPub[3] = tidx * cutlass.Int32(32) + bit_pos
                    cute.arch.sync_threads()
                    cut_id = sPub[3]

                # ---- 4. ordered emit of the selection bitmap.
                out_row = _global_address(mTopkIdx.iterator) + cutlass.Int64(
                    q_global
                ) * cutlass.Int64(self.topk * 4)
                if cutlass.const_expr(n_keys <= FEW_ROW_COUNT_EMIT_KEYS):
                    # Bitmap word ``warp + j * num_warps`` holds blocks
                    # [32 * word, 32 * word + 32): each warp publishes the winner
                    # count of each of its words, and after one barrier every
                    # warp sums, per key slot, the counts of all lower slots and
                    # of the lower warps of its own slot (two warp reductions per
                    # slot). Every selected key then writes its own slot: the
                    # same ascending positions as a CTA scan of the bitmap.
                    for j in cutlass.range_constexpr(n_keys):
                        key = rKeys[j]
                        block_id = tidx + cutlass.Int32(j * threads)
                        # Without ties ``cut_id`` admits every key equal to ``sel``.
                        take = key > sel or (key == sel and block_id <= cut_id)
                        sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                        if lane == cutlass.Int32(0):
                            sBitmap[warp + cutlass.Int32(j * num_warps)] = (
                                cutlass.Uint32(cute.arch.popc(sel_bits))
                            )
                    cute.arch.sync_threads()
                    lanes_below = (
                        cutlass.Uint32(1) << cutlass.Uint32(lane)
                    ) - cutlass.Uint32(1)
                    slot_base = cutlass.Int32(self.init_blocks)
                    for j in cutlass.range_constexpr(n_keys):
                        word_count = cutlass.Int32(0)
                        if lane < cutlass.Int32(num_warps):
                            word_count = cutlass.Int32(
                                sBitmap[lane + cutlass.Int32(j * num_warps)]
                            )
                        lower_count = cutlass.Int32(0)
                        if lane < warp:
                            lower_count = word_count
                        slot_total = _warp_sum_s32(word_count)
                        slot_lower = _warp_sum_s32(lower_count)
                        key = rKeys[j]
                        block_id = tidx + cutlass.Int32(j * threads)
                        take = key > sel or (key == sel and block_id <= cut_id)
                        sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                        if take:
                            slot = (
                                slot_base
                                + slot_lower
                                + cutlass.Int32(cute.arch.popc(sel_bits & lanes_below))
                            )
                            _store_global_b32(
                                out_row + cutlass.Int64(slot) * cutlass.Int64(4),
                                block_id,
                            )
                        slot_base = slot_base + slot_total
                else:
                    for j in cutlass.range_constexpr(n_keys):
                        key = rKeys[j]
                        block_id = tidx + cutlass.Int32(j * threads)
                        # Without ties ``cut_id`` admits every key equal to ``sel``.
                        take = key > sel or (key == sel and block_id <= cut_id)
                        sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                        if lane == cutlass.Int32(0):
                            sBitmap[warp + cutlass.Int32(j * num_warps)] = sel_bits
                    cute.arch.sync_threads()
                    word_bits = cutlass.Uint32(0)
                    if tidx < cutlass.Int32(self.bitmap_words):
                        word_bits = sBitmap[tidx]
                    word_count = cutlass.Int32(cute.arch.popc(word_bits))
                    pos = self._cta_exclusive_scan(word_count, sScan, warp, lane) + cutlass.Int32(
                        self.init_blocks
                    )
                    # Long rows leave few winners per word: each word's owner
                    # writes its set bits in ascending order.
                    while word_bits != cutlass.Uint32(0):
                        lowest = word_bits & (cutlass.Uint32(0) - word_bits)
                        bit_idx = cutlass.Int32(cute.arch.bfind(lowest))
                        _store_global_b32(
                            out_row + cutlass.Int64(pos) * cutlass.Int64(4),
                            tidx * cutlass.Int32(32) + bit_idx,
                        )
                        pos = pos + cutlass.Int32(1)
                        word_bits = word_bits ^ lowest
                if tidx == cutlass.Int32(0):
                    _store_global_b32(
                        out_row + cutlass.Int64(self.topk - 1) * cutlass.Int64(4),
                        frontier,
                    )
                    mTopkLength[q_global] = cutlass.Int32(self.topk)
                if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
                    if warp == cutlass.Int32(0):
                        _store_forced_global(
                            out_row, frontier, lane, self.topk, self.init_blocks, self.local_blocks
                        )
            else:
                # Rows of at most TopK visible blocks take every block (no loads).
                if warp == cutlass.Int32(0):
                    _store_short_row(
                        mTopkIdx, mTopkLength, q_global, visible_blocks, lane, self.topk
                    )


class TopkStateSm100(enum.IntEnum):
    """Per-query selection state kept in shared memory."""

    Found = 0
    RadixHigh = 1
    RadixMiddle = 2
    RadixLower = 3
    RadixLow = 4
    TieCount = 5
    FinalFound = 6
    # Unsigned range (minimum, maximum) of the ordered keys a one-row FP32
    # chain retains first: the prefilter's candidates or the high digit's
    # threshold bucket.
    BucketMin = 7
    BucketMax = 8
    # Ranked words of a prefiltered row whose maximum is the row maximum.
    TopWords = 9


class InferenceIndexerTopkSm100:
    """Select the exact top-128 score blocks of every query row."""

    def __init__(
        self,
        *,
        q_heads: int = 16,
        block_size: int = 16,
        topk: int = 128,
        init_blocks: int = 0,
        local_blocks: int = 1,
        threads_per_cta: int = 512,
        num_bins: int = 2048,
        causal: bool = True,
        use_pdl: bool = False,
        max_kv_blocks: int = 32768,
        stage_row_in_smem: bool = False,
        few_row_selector: bool = False,
        few_row_bulk_rows: bool = False,
        prefer_staged_radix: bool = False,
        solo_row_waves: int = SOLO_ONE_ROW_WAVES,
        wide_one_row_max_rows: int = WIDE_ONE_ROW_MAX_ROWS,
        word_prefilter_min_words: int = WORD_PREFILTER_MIN_WORDS,
        _q_per_cta: int = 2,
        _device_limits: Optional[_DeviceLimits] = None,
        _solo_row: bool = False,
        _min_row_blocks: int = 0,
    ):
        if (q_heads, block_size, topk) != (16, 16, 128):
            raise ValueError("TopK requires q_heads=16, block_size=16, topk=128")
        if num_bins != 2048:
            raise ValueError("TopK requires 2048 bins")
        # 65536-block launches run one-row radix CTAs only (``_dispatch``).
        base_cta_shape = (threads_per_cta, max_kv_blocks) in (
            (256, 4096),
            (256, 8192),
            (512, 16384),
            (512, 32768),
            (512, 65536),
        )
        wide_one_row_shape = _q_per_cta == 1 and (
            (threads_per_cta, max_kv_blocks)
            in (
                (512, 4096),
                (512, 8192),
                (1024, 16384),
                (1024, 32768),
                (1024, 65536),
            )
        )
        if not (base_cta_shape or wide_one_row_shape):
            raise ValueError("TopK requires a supported tier/thread shape")
        if not (init_blocks >= 0 and local_blocks >= 1 and init_blocks + local_blocks <= topk):
            raise ValueError("TopK forced blocks need init_blocks >= 0, local_blocks >= 1 and init_blocks + local_blocks <= topk")
        if not causal:
            raise NotImplementedError("TopK requires causal=True")
        if _q_per_cta not in (1, 2):
            raise ValueError("TopK requires one or two query rows per CTA")

        self.q_heads = q_heads
        self.block_size = block_size
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        # Ranked rows (more than TopK visible blocks) fill the slots their
        # forced blocks leave: the score GEMM stores the sentinel there, so
        # ranking [0, V - 1) never picks one.
        self.need = topk - init_blocks - local_blocks
        # The radix threshold searches look for the max(need, 1)-th largest
        # key: a row without ranked slots (init_blocks + local_blocks ==
        # topk) still publishes a threshold, its maximum, with nothing
        # counted above it, so the finalize keeps need - found = 0 blocks.
        self.search_need = max(self.need, 1)
        self.threads_per_cta = threads_per_cta
        self.num_bins = num_bins
        self.causal = causal
        self.use_pdl = use_pdl
        self.q_per_cta = _q_per_cta
        # ``stage_row_in_smem``: one-row FP32 radix CTAs keep the copy of the
        # row their first (vectorized) histogram pass loads in shared memory,
        # and every later pass reads the staged keys instead of global memory.
        # Rows of the 65536-block tier do not fit and stay in global memory.
        self.stage_row_in_smem = (
            stage_row_in_smem and max_kv_blocks <= SHARED_ROW_MAX_BLOCKS
        )
        self._staged_row = None
        self._word_max = None
        # ``few_row_selector``: FP32 launches below the warp-path cutoff run
        # one register-resident ``_FewRowSelector`` CTA per row (tiers it
        # supports) instead of the radix CTAs. 8192- and 16384-tier launches
        # of at most ``sm_count`` rows size the CTA's key slots per thread by
        # the public score-row stride (``_few_row_stride_ladder_launch``);
        # 16384-tier strides above 10240 blocks and launches of more rows
        # stage each row in the sixteen-warp ``_SplitRowSelector`` CTA.
        self.few_row_selector = few_row_selector
        # ``few_row_bulk_rows``: FP32 launches of the 4096 tier between the
        # warp-path and bulk cutoffs select each row in one 128-thread CTA
        # instead of one single-warp staged-row CTA: register-resident
        # (``_FewRowSelector``) while the score-row stride fits 2048 blocks,
        # staged with four-warp passes (``_SplitRowSelector``) above; strides
        # of 1025-2048 blocks keep the staged-row CTAs past
        # ``few_row_wide_key_max_rows`` launch rows. FP32 8192-tier launches
        # past the bulk cutoff stage each row in that four-warp CTA too
        # instead of the warp-per-row selector. Requires ``few_row_selector``.
        if few_row_bulk_rows and not few_row_selector:
            raise ValueError("few_row_bulk_rows requires few_row_selector")
        self.few_row_bulk_rows = few_row_bulk_rows
        # The register-resident few-row CTAs of the 4096 tier release their
        # PDL dependents at entry on launches of at most
        # FEW_ROW_EARLY_DEPENDENT_ROWS rows (``_FewRowSelector``
        # ``early_dependents``).
        self.few_row_early_dependents = few_row_selector and max_kv_blocks <= 4096
        self.threads_per_q = self.threads_per_cta // self.q_per_cta
        self.num_warps = self.threads_per_cta // cute.arch.WARP_SIZE
        # Device capacities are queried on the plain-Python construction path,
        # before ``cute.compile`` starts tracing.  Nested one-row variants are
        # created during that trace and reuse the resolved values.
        limits = _query_device_limits() if _device_limits is None else _device_limits
        self.device_limits = limits
        self.sm_count = limits.sm_count
        # SM103 takes the 65536-block FP32 dispatch of ``_dispatch``; SM100
        # keeps its own dispatch.
        self.native_sm103 = limits.native_sm103
        # The 12- and 16-key few-row CTAs beat the single-warp staged-row CTAs
        # of ``_dispatch`` only while a launch needs at most one and a half
        # waves of resident few-row CTAs; past that their longer per-row
        # chains lose to the staged-row CTAs, which keep every row of the
        # launch resident at once. The threshold scales with the queried SM
        # count.
        self.few_row_wide_key_max_rows = self.sm_count * FEW_ROW_WIDE_KEY_ROWS_PER_SM
        self.max_threads_per_sm = limits.max_threads_per_sm
        self.max_smem_per_sm = limits.max_smem_per_sm
        self.max_regs_per_sm = limits.max_regs_per_sm
        self.max_smem_per_cta = limits.max_smem_per_cta
        self.max_ctas_per_sm = limits.max_ctas_per_sm
        self.l2_bytes = limits.l2_bytes
        # Rows the warp-per-row kernel keeps resident in one device wave.
        # Smaller FP32 launches are bound by each row's chain of dependent
        # global round trips, so they stage the row in shared memory with one
        # bulk copy instead.
        warp_row_ctas_per_sm = max(
            1,
            min(
                self.max_threads_per_sm // (WARP_ROW_CTA_WARPS * 32),
                self.max_regs_per_sm // (WARP_ROW_CTA_WARPS * 32 * WARP_ROW_REG_BUDGET),
            ),
        )
        self.bulk_row_cutoff = self.sm_count * warp_row_ctas_per_sm * WARP_ROW_CTA_WARPS
        # The warp-per-row selector streams each row with a single warp; it
        # takes over once the launch supplies at least 1/WARP_ROW_OCCUPANCY_DIV
        # of the device's resident-warp capacity in rows.
        self.warp_row_cutoff = max(
            1,
            self.sm_count * (self.max_threads_per_sm // 32) // WARP_ROW_OCCUPANCY_DIV,
        )
        # Radix-path launches hold fewer than ``warp_row_cutoff`` rows; their
        # CTAs hint each row's eligible prefix into L2 only while that many
        # rows of the call's score-row stride fit in the queried L2.
        self.radix_prefetch_rows = self.warp_row_cutoff
        # 65536-block rows on SM103: only the resident rows are in flight, so
        # a row is hinted when that many rows of its own eligible prefix fit
        # in the queried L2.
        self.resident_rows = self.sm_count * max(
            1, self.max_threads_per_sm // self.threads_per_cta
        ) * self.q_per_cta
        # Bitmap capacity in score blocks per query row.  Both bitmap planes
        # hold ``max_kv_blocks`` bits and the finalize scan assigns
        # ``words_per_thread`` consecutive 32-bit words to each of the
        # ``threads_per_q`` threads of a query group.
        self.max_kv_blocks = max_kv_blocks
        self.bitmap_words = self.max_kv_blocks // 32
        self.words_per_thread = (
            self.bitmap_words + self.threads_per_q - 1
        ) // self.threads_per_q
        self.min_blocks_per_mp = max(1, self.max_threads_per_sm // self.threads_per_cta)
        # ``_solo_row``: one-row CTAs of a launch that needs at most one CTA
        # per SM (65536-block tier, SM103). Every row pass streams the row
        # from global memory, so these CTAs trade the register cap of a
        # second resident CTA (which they never use) for more loads in flight
        # per thread: the histogram pass issues ``row_load_batch`` vectors
        # before binning any, and the partition pass loads
        # ``partition_word_unroll`` words per step.
        self.solo_row = bool(_solo_row) and _q_per_cta == 1
        # ``_min_row_blocks`` (> 0, one-row CTAs): rows of fewer visible
        # blocks were selected by the warp-per-row grid launched before this
        # one; their CTAs exit before the PDL wait.
        if _min_row_blocks > 0 and _q_per_cta != 1:
            raise ValueError("_min_row_blocks needs one-row CTAs")
        self.min_row_blocks = _min_row_blocks
        self.row_load_batch = 1
        self.partition_word_unroll = 4
        # Word-maximum pass trips per thread (warp strides of loads issued
        # before any fold): the solo CTAs' register budget holds two.
        self.word_max_batch = 1
        if self.solo_row:
            self.min_blocks_per_mp = 1
            self.row_load_batch = 4
            self.partition_word_unroll = 8
            self.word_max_batch = 2
        # Histogram rows carry one padding word per ``histogram_group_size``
        # bins: groups of 32 in 256-thread CTAs, groups of 8 in wider CTAs.
        self.histogram_group_size = 32 if threads_per_cta == 256 else 8
        self.histogram_group_stride = self.histogram_group_size + 1
        self.high_histogram_stride = (
            self.num_bins // self.histogram_group_size * self.histogram_group_stride
        )
        self.low_num_bins = 256
        self.low_histogram_stride = (
            self.low_num_bins // self.histogram_group_size * self.histogram_group_stride
        )
        # Low rows keep their padding words: the branch-free full-word
        # partition sends non-candidate increments to the first one.
        self.low_row_stride = self.low_histogram_stride
        # FP32 rows whose step-1 tie bucket fits one warp are finished by an
        # exact pairwise rank over its (remaining key bits, block id) list.
        self.tie_capacity = cute.arch.WARP_SIZE
        # One-row CTAs may replace FP32 radix steps 2-3 by the one-warp tie
        # rank; paired CTAs keep the radix tail, which overlaps with the other
        # row's work.
        self.use_tie_rank = self.q_per_cta == 1
        # SM103 one-row CTAs of the 65536-block tier (rows stay in global
        # memory) bound long FP32 rows by their word maxima before any radix
        # pass (``_select_full_topk``); SM100 runs the full radix passes.
        self.word_prefilter = (
            self.q_per_cta == 1
            and self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS
            and self.native_sm103
            and not self.stage_row_in_smem
        )
        # The forward's cutoffs of that dispatch: ``wide_one_row_max_rows``
        # (``_dispatch``) and ``word_prefilter_min_words``
        # (``_select_full_topk``). Static host configuration of the forward,
        # whose compile key names the forward; the one-row variants a launch
        # creates inherit them.
        if type(wide_one_row_max_rows) is not int or wide_one_row_max_rows < 0:
            raise ValueError("TopK requires wide_one_row_max_rows >= 0")
        if type(word_prefilter_min_words) is not int or word_prefilter_min_words < self.need:
            # The bound is the need-th largest word maximum, so a prefiltered
            # row must hold at least ``need`` ranked words.
            raise ValueError("TopK requires word_prefilter_min_words >= the ranked slots")
        self.wide_one_row_max_rows = wide_one_row_max_rows
        self.word_prefilter_min_words = word_prefilter_min_words
        self.prefer_staged_radix = prefer_staged_radix
        self.solo_row_waves = solo_row_waves

    @cute.jit
    def _ordered_fp32(self, value: cutlass.Float32) -> cutlass.Uint32:
        return self._ordered_fp32_bits(_float_as_uint32(value))

    @cute.jit
    def _ordered_fp16_high(self, high_bits: cutlass.Uint32) -> cutlass.Uint32:
        """Left-aligned key of FP16 bits held in [31:16] with zeros below.

        The FP32 map applied to the left-aligned pattern is exactly the
        order of FP32 widening and leaves the low half zero.
        """

        return self._ordered_fp32_bits(high_bits)

    @cute.jit
    def _ordered_fp32_bits(self, bits: cutlass.Uint32) -> cutlass.Uint32:
        sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Int32(31))
        # Non-negative scores map to ``bits | 0x80000000``; negative scores
        # map to ``-bits`` (``~(bits - 1)``), which reverses their magnitude
        # order below 0x80000000 and sends -0.0 exactly onto +0.0's key, so
        # IEEE equality of signed zeros needs no separate compare/select.
        return (bits + sign_fill) ^ (sign_fill | cutlass.Uint32(0x80000000))

    @cute.jit
    def _load_ordered_key(
        self,
        mScoreRow: cute.Tensor,
        block_id: cutlass.Int32,
    ) -> cutlass.Uint32:
        # Every slot read holds a non-NaN score, so loads need no NaN check.
        # FP16 keys are lossless, ordered as the FP32 widening, and
        # left-aligned so radix steps 0-1 consume all 16 bits.
        if cutlass.const_expr(mScoreRow.element_type == cutlass.Float16):
            bits = cutlass.Uint32(_half_as_uint16(mScoreRow[block_id]))
            return self._ordered_fp16_high(bits << cutlass.Int32(16))
        score = mScoreRow[block_id].to(cutlass.Float32)
        return self._ordered_fp32(score)

    @cute.jit
    def _clear_histograms(
        self,
        sHighHistogram: cute.Tensor,
        sLowHistogram: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        """Zero this query group's disjoint high- and low-digit rows."""

        rZero = cute.make_rmem_tensor((4,), cutlass.Int32)
        rZero.fill(cutlass.Int32(0))
        q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        high_vectors = cutlass.const_expr(self.high_histogram_stride // 4)
        low_vectors = cutlass.const_expr(self.low_histogram_stride // 4)
        high_waves = cutlass.const_expr(
            (high_vectors + self.threads_per_q - 1) // self.threads_per_q
        )
        low_waves = cutlass.const_expr(
            (low_vectors + self.threads_per_q - 1) // self.threads_per_q
        )
        for wave in cutlass.range_constexpr(high_waves):
            vector_idx = group_tidx + cutlass.Int32(wave * self.threads_per_q)
            if vector_idx < cutlass.Int32(high_vectors):
                offset = (
                    q_in_pair * self.high_histogram_stride
                    + vector_idx * cutlass.Int32(4)
                )
                sVector = cute.make_tensor(
                    sHighHistogram.iterator + offset,
                    cute.make_layout((4,)),
                )
                cute.autovec_copy(rZero, sVector)
        for wave in cutlass.range_constexpr(low_waves):
            vector_idx = group_tidx + cutlass.Int32(wave * self.threads_per_q)
            if vector_idx < cutlass.Int32(low_vectors):
                offset = q_in_pair * self.low_row_stride + vector_idx * cutlass.Int32(4)
                sVector = cute.make_tensor(
                    sLowHistogram.iterator + offset,
                    cute.make_layout((4,)),
                )
                cute.autovec_copy(rZero, sVector)

    @cute.jit
    def _histogram_bin(self, bin_idx: cutlass.Int32) -> cutlass.Int32:
        return bin_idx + bin_idx // cutlass.Int32(self.histogram_group_size)

    @cute.jit
    def _q_group_barrier(self, q_in_pair: cutlass.Int32):
        """Named barrier over the ``threads_per_q`` threads of one query group."""

        if cutlass.const_expr(self.q_per_cta == 1):
            cute.arch.sync_threads()
        elif cutlass.const_expr(self.threads_per_cta == 512):
            if q_in_pair == cutlass.Int32(0):
                cute.arch.barrier(barrier_id=1, number_of_threads=256)
            else:
                cute.arch.barrier(barrier_id=2, number_of_threads=256)
        else:
            if q_in_pair == cutlass.Int32(0):
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
            else:
                cute.arch.barrier(barrier_id=2, number_of_threads=128)

    @cute.jit
    def _q_group_scan_inclusive(
        self,
        value: cutlass.Int32,
        sWarpSums: cute.Tensor,
        q_in_pair: cutlass.Int32,
        group_tidx: cutlass.Int32,
    ) -> cutlass.Int32:
        group_warps = cutlass.const_expr(self.num_warps // self.q_per_cta)
        warp_idx = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        value = _warp_scan_inclusive(value, lane_idx, cute.arch.WARP_SIZE)
        warp_base = q_in_pair * cutlass.Int32(group_warps)
        if lane_idx == cutlass.Int32(cute.arch.WARP_SIZE - 1):
            sWarpSums[warp_base + warp_idx] = value
        self._q_group_barrier(q_in_pair)

        # Warp totals stay unchanged until the caller's next barrier, so each
        # warp sums its predecessors with one reduction instead of a second
        # publication barrier.
        warp_term = cutlass.Int32(0)
        if lane_idx < warp_idx:
            warp_term = sWarpSums[warp_base + lane_idx]
        warp_before = cute.arch.warp_redux_sync(warp_term, "add")
        value = value + warp_before
        return value

    @cute.jit
    def _partial_group_scan_inclusive(
        self,
        value: cutlass.Int32,
        sWarpSums: cute.Tensor,
        group_tidx: cutlass.Int32,
        active_threads: cutlass.Constexpr[int],
    ) -> cutlass.Int32:
        """Inclusive scan over a leading warp-aligned subset of one CTA."""

        warp_idx = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        value = _warp_scan_inclusive(value, lane_idx, cute.arch.WARP_SIZE)
        if lane_idx == cutlass.Int32(cute.arch.WARP_SIZE - 1):
            sWarpSums[warp_idx] = value
        cute.arch.barrier(barrier_id=3, number_of_threads=active_threads)

        warp_term = cutlass.Int32(0)
        if lane_idx < warp_idx:
            warp_term = sWarpSums[lane_idx]
        warp_before = cute.arch.warp_redux_sync(warp_term, "add")
        value = value + warp_before
        return value

    @cute.jit
    def _write_radix_threshold(
        self,
        sState: cute.Tensor,
        q_in_pair: cutlass.Int32,
        step: cutlass.Constexpr[int],
        found_before: cutlass.Int32,
        threshold: cutlass.Int32,
        above: cutlass.Int32,
    ):
        """Publish the unique threshold bin and its strictly-greater count."""

        sStateRow = sState[(q_in_pair, None)]
        sStateRow[int(TopkStateSm100.Found)] = found_before + above
        if cutlass.const_expr(step == 0):
            sStateRow[int(TopkStateSm100.RadixHigh)] = threshold
        elif cutlass.const_expr(step == 1):
            sStateRow[int(TopkStateSm100.RadixMiddle)] = threshold
        elif cutlass.const_expr(step == 2):
            sStateRow[int(TopkStateSm100.RadixLower)] = threshold
        else:
            sStateRow[int(TopkStateSm100.RadixLow)] = threshold

    @cute.jit
    def _find_radix_threshold_pair(
        self,
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sState: cute.Tensor,
        step: cutlass.Constexpr[int],
        found_before: cutlass.Int32,
        need: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        group_tidx: cutlass.Int32,
        num_bins: cutlass.Constexpr[int],
        clear_after: cutlass.Constexpr[bool],
    ):
        """Find the descending threshold without retaining per-thread bins."""

        sHistogramRow = sHistogram[(q_in_pair, None)]
        if cutlass.const_expr(num_bins == cute.arch.WARP_SIZE):
            # A final 5-bit digit has one warp of bins: warp 0 of the query
            # group scans it without the cross-warp scratch.
            lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
            if group_tidx < cutlass.Int32(cute.arch.WARP_SIZE):
                bin_idx = cutlass.Int32(num_bins - 1) - lane_idx
                physical_bin = self._histogram_bin(bin_idx)
                count = sHistogramRow[physical_bin]
                inclusive = _warp_scan_inclusive(count, lane_idx, cute.arch.WARP_SIZE)
                running = inclusive - count
                if cutlass.const_expr(clear_after):
                    sHistogramRow[physical_bin] = cutlass.Int32(0)
                owns_need = count > cutlass.Int32(0)
                owns_need = owns_need and running < need
                owns_need = owns_need and running + count >= need
                # Every lane must consume the previous Found value before
                # the threshold owner publishes the next radix state.
                cute.arch.sync_warp()
                if owns_need:
                    self._write_radix_threshold(
                        sState,
                        q_in_pair,
                        step,
                        found_before,
                        bin_idx,
                        running,
                    )
        elif cutlass.const_expr(num_bins < self.threads_per_q):
            # A 256-bin digit in a one-row CTA of 512 or more threads: the
            # leading ``num_bins`` threads scan it and the rest go straight to
            # the caller's publication barrier.
            if group_tidx < cutlass.Int32(num_bins):
                bin_idx = cutlass.Int32(num_bins - 1) - group_tidx
                physical_bin = self._histogram_bin(bin_idx)
                count = sHistogramRow[physical_bin]
                inclusive = self._partial_group_scan_inclusive(
                    count, sWarpSums, group_tidx, num_bins
                )
                running = inclusive - count
                if cutlass.const_expr(clear_after):
                    sHistogramRow[physical_bin] = cutlass.Int32(0)
                if (
                    count > cutlass.Int32(0)
                    and running < need
                    and running + count >= need
                ):
                    self._write_radix_threshold(
                        sState,
                        q_in_pair,
                        step,
                        found_before,
                        bin_idx,
                        running,
                    )
        else:
            # Wider scans use every warp in the query group.  First sum each
            # thread's disjoint descending range without clearing any bins.
            items_per_thread = cutlass.const_expr(num_bins // self.threads_per_q)
            local_sum = cutlass.Int32(0)
            for item in cutlass.range_constexpr(items_per_thread):
                bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
                physical_bin = self._histogram_bin(bin_idx)
                count = sHistogramRow[physical_bin]
                local_sum = local_sum + count

            lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
            warp_idx = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
            group_warps = cutlass.const_expr(self.threads_per_q // cute.arch.WARP_SIZE)
            warp_base = q_in_pair * cutlass.Int32(group_warps)

            # One hardware reduction produces each warp total.  Only the
            # unique warp containing ``need`` pays the lane-prefix scan.
            warp_total = cute.arch.warp_redux_sync(local_sum, "add")
            if lane_idx == cutlass.Int32(0):
                sWarpSums[warp_base + warp_idx] = warp_total
            self._q_group_barrier(q_in_pair)

            warp_term = cutlass.Int32(0)
            if lane_idx < warp_idx:
                warp_term = sWarpSums[warp_base + lane_idx]
            warp_before = cute.arch.warp_redux_sync(warp_term, "add")
            warp_after = warp_before + warp_total
            if warp_before < need and warp_after >= need:
                thread_inclusive = _warp_scan_inclusive(
                    local_sum, lane_idx, cute.arch.WARP_SIZE
                )
                running = warp_before + thread_inclusive - local_sum
                owns_need = local_sum > cutlass.Int32(0)
                owns_need = owns_need and running < need
                owns_need = owns_need and thread_inclusive + warp_before >= need
                if owns_need:
                    for item in cutlass.range_constexpr(items_per_thread):
                        bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
                        count = sHistogramRow[self._histogram_bin(bin_idx)]
                        if (
                            count > cutlass.Int32(0)
                            and running < need
                            and running + count >= need
                        ):
                            self._write_radix_threshold(
                                sState,
                                q_in_pair,
                                step,
                                found_before,
                                cutlass.Int32(bin_idx),
                                running,
                            )
                        running = running + count

            if cutlass.const_expr(clear_after):
                for item in cutlass.range_constexpr(items_per_thread):
                    bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
                    sHistogramRow[self._histogram_bin(bin_idx)] = cutlass.Int32(0)

    @cute.jit
    def _radix_bin(
        self,
        key: cutlass.Uint32,
        step: cutlass.Constexpr[int],
        is_fp16: cutlass.Constexpr[bool],
    ) -> cutlass.Int32:
        if cutlass.const_expr(step == 4):
            # Key bits below the shared step-0/1 prefix of FP32 tie lists.
            return cutlass.Int32(key & cutlass.Uint32(0x1FFF))
        if cutlass.const_expr(step == 0):
            return cutlass.Int32((key >> 21) & cutlass.Uint32(0x7FF))
        if cutlass.const_expr(step == 1):
            if cutlass.const_expr(is_fp16):
                return cutlass.Int32((key >> 16) & cutlass.Uint32(0x1F))
            return cutlass.Int32((key >> 13) & cutlass.Uint32(0xFF))
        if cutlass.const_expr(step == 2):
            return cutlass.Int32((key >> 5) & cutlass.Uint32(0xFF))
        return cutlass.Int32(key & cutlass.Uint32(0x1F))

    def _score_row(self, mTopkScore: cute.Tensor, q_global: cutlass.Int32):
        """The row's scores: the staged shared copy when present."""
        if self._staged_row is not None:
            return self._staged_row
        return mTopkScore[(q_global, None)]

    @cute.jit
    def _build_full_histogram(
        self,
        step: cutlass.Constexpr[int],
        mTopkScore: cute.Tensor,
        sHighHistogram: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Histogram radix digit ``step`` of every eligible block's key."""

        is_fp16 = cutlass.const_expr(mTopkScore.element_type == cutlass.Float16)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        mScoreRow = mTopkScore[(q_global, None)]
        sHighRow = sHighHistogram[(q_in_pair, None)]
        # The ranked range starts at block 0 (forced init blocks hold the
        # sentinel and rank last) and rows start 16-byte aligned (aligned
        # base, row stride a multiple of 32 scores): threads read whole
        # 16-byte vectors inside [0, eligible_end) and the sub-vector tail
        # with scalar loads, so the frontier and the slots beyond it are
        # never read.
        vector_size = cutlass.const_expr(8 if is_fp16 else 4)
        full_vectors = eligible_end // cutlass.Int32(vector_size)
        row_address = _global_address(mScoreRow.iterator)
        # Bind the staged row locally: dynamic regions below write through it.
        staged_row = self._staged_row
        staged = cutlass.const_expr(staged_row is not None)
        staged_address = cutlass.Int32(0)
        if cutlass.const_expr(staged):
            staged_address = staged_row.iterator.toint()
        if cutlass.const_expr(staged):
            # Staged one-row CTAs issue up to ``stage_batch`` vector loads per
            # thread before histogramming any of them, so the row costs one
            # global round trip per batch instead of one per vector.
            stage_batch = cutlass.const_expr(4)
            batch_stride = cutlass.const_expr(self.threads_per_q * stage_batch)
            for batch_start in range(group_tidx, full_vectors, batch_stride):
                batch_words = []
                for item in cutlass.range_constexpr(stage_batch):
                    vector_idx = batch_start + cutlass.Int32(item * self.threads_per_q)
                    vector_valid = cutlass.Int32(0)
                    if vector_idx < full_vectors:
                        vector_valid = cutlass.Int32(1)
                    batch_words.append(
                        _load_global_v4_b32_if(
                            row_address + cutlass.Int64(vector_idx) * cutlass.Int64(16),
                            vector_valid,
                        )
                    )
                for item in cutlass.range_constexpr(stage_batch):
                    vector_idx = batch_start + cutlass.Int32(item * self.threads_per_q)
                    if vector_idx < full_vectors:
                        words = batch_words[item]
                        _store_shared_v4_b32(
                            staged_address + vector_idx * cutlass.Int32(16),
                            words[0],
                            words[1],
                            words[2],
                            words[3],
                        )
                        for word_item in cutlass.range_constexpr(4):
                            bin_idx = self._radix_bin(
                                self._ordered_fp32_bits(words[word_item]), step, is_fp16
                            )
                            cute.arch.atomic_add(
                                (sHighRow.iterator + self._histogram_bin(bin_idx)).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
        elif cutlass.const_expr(self.row_load_batch > 1):
            # Solo one-row CTAs: ``row_load_batch`` vector loads per thread in
            # flight before any of them is binned, so a row streamed from
            # global memory costs one round trip per batch.
            load_batch = cutlass.const_expr(self.row_load_batch)
            batch_stride = cutlass.const_expr(self.threads_per_q * load_batch)
            for batch_start in range(group_tidx, full_vectors, batch_stride):
                batch_words = []
                for item in cutlass.range_constexpr(load_batch):
                    vector_idx = batch_start + cutlass.Int32(item * self.threads_per_q)
                    vector_valid = cutlass.Int32(0)
                    if vector_idx < full_vectors:
                        vector_valid = cutlass.Int32(1)
                    batch_words.append(
                        _load_global_v4_b32_if(
                            row_address + cutlass.Int64(vector_idx) * cutlass.Int64(16),
                            vector_valid,
                        )
                    )
                for item in cutlass.range_constexpr(load_batch):
                    vector_idx = batch_start + cutlass.Int32(item * self.threads_per_q)
                    if vector_idx < full_vectors:
                        words = batch_words[item]
                        keys = []
                        for word_item in cutlass.range_constexpr(4):
                            word = words[word_item]
                            if cutlass.const_expr(is_fp16):
                                keys.append(
                                    self._ordered_fp16_high(word << cutlass.Int32(16))
                                )
                                keys.append(
                                    self._ordered_fp16_high(
                                        word & cutlass.Uint32(0xFFFF0000)
                                    )
                                )
                            else:
                                keys.append(self._ordered_fp32_bits(word))
                        for key_item in cutlass.range_constexpr(vector_size):
                            bin_idx = self._radix_bin(keys[key_item], step, is_fp16)
                            cute.arch.atomic_add(
                                (sHighRow.iterator + self._histogram_bin(bin_idx)).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
        else:
            for vector_idx in range(group_tidx, full_vectors, self.threads_per_q):
                words = _load_global_v4_b32(
                    row_address + cutlass.Int64(vector_idx) * cutlass.Int64(16)
                )
                keys = []
                for word_item in cutlass.range_constexpr(4):
                    word = words[word_item]
                    if cutlass.const_expr(is_fp16):
                        keys.append(self._ordered_fp16_high(word << cutlass.Int32(16)))
                        keys.append(
                            self._ordered_fp16_high(word & cutlass.Uint32(0xFFFF0000))
                        )
                    else:
                        keys.append(self._ordered_fp32_bits(word))
                for key_item in cutlass.range_constexpr(vector_size):
                    bin_idx = self._radix_bin(keys[key_item], step, is_fp16)
                    cute.arch.atomic_add(
                        (sHighRow.iterator + self._histogram_bin(bin_idx)).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
        block_id = full_vectors * cutlass.Int32(vector_size) + group_tidx
        if block_id >= eligible_begin and block_id < eligible_end:
            if cutlass.const_expr(staged):
                staged_row[block_id] = mScoreRow[block_id]
            key = self._load_ordered_key(mScoreRow, block_id)
            bin_idx = self._radix_bin(key, step, is_fp16)
            cute.arch.atomic_add(
                (sHighRow.iterator + self._histogram_bin(bin_idx)).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _partition_high_to_bitmap(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Partition the high digit and retain its threshold bucket as bits.

        One-row FP32 CTAs also fold the bucket's key range (minimum,
        maximum) into the row's state, one warp reduction per trip.
        """

        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        warp_in_group = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        group_warps = cutlass.const_expr(self.threads_per_q // cute.arch.WARP_SIZE)
        is_fp16 = cutlass.const_expr(mTopkScore.element_type == cutlass.Float16)
        bitmap_words = cute.ceil_div(eligible_end + cutlass.Int32(1), 32)
        sCandidateRow = sCandidateBitmap[(q_in_pair, None)]
        sSelectedRow = sSelectedBitmap[(q_in_pair, None)]
        sLowRow = sLowHistogram[(q_in_pair, None)]
        sStateRow = sState[(q_in_pair, None)]
        threshold = sStateRow[int(TopkStateSm100.RadixHigh)]
        mScoreRow = self._score_row(mTopkScore, q_global)
        # Rows staged in shared memory (tiers up to SHARED_ROW_MAX_BLOCKS)
        # keep the plain pass: their key reloads are cheap shared loads.
        track_range = cutlass.const_expr(
            self.q_per_cta == 1 and not is_fp16 and self._staged_row is None
        )

        # Words that lie entirely inside the ranked range [0, eligible_end)
        # take a branch-free path in groups of ``word_unroll`` words: no range
        # or frontier checks, and the next-digit histogram increment is a
        # predicated shared reduction instead of a divergent branch.
        word_unroll = cutlass.const_expr(self.partition_word_unroll)
        full_groups = (eligible_end // cutlass.Int32(32)) // cutlass.Int32(word_unroll)
        if full_groups < cutlass.Int32(0):
            full_groups = cutlass.Int32(0)
        # Both loop bounds are warp-uniform, so the ballots below need no
        # divergence fallback.
        full_groups = cute.arch.make_warp_uniform(full_groups)
        for word_group in range(
            cute.arch.make_warp_uniform(warp_in_group), full_groups, group_warps
        ):
            word_base = word_group * cutlass.Int32(word_unroll)
            keys = []
            for item in cutlass.range_constexpr(word_unroll):
                block_id = (word_base + cutlass.Int32(item)) * cutlass.Int32(
                    32
                ) + lane_idx
                keys.append(self._load_ordered_key(mScoreRow, block_id))
            trip_min = cutlass.Uint32(0xFFFFFFFF)
            trip_max = cutlass.Uint32(0)
            for item in cutlass.range_constexpr(word_unroll):
                word_idx = word_base + cutlass.Int32(item)
                high = self._radix_bin(keys[item], 0, is_fp16)
                middle = self._radix_bin(keys[item], 1, is_fp16)
                if cutlass.const_expr(track_range):
                    if high == threshold:
                        if keys[item] < trip_min:
                            trip_min = keys[item]
                        if keys[item] > trip_max:
                            trip_max = keys[item]
                # FP32 keys increment from every lane: lanes outside the
                # threshold bucket hit the row's first padding word, which no
                # bin maps to and no scan reads.  FP16 (5-bit second digit)
                # uses a predicated reduction instead.
                if cutlass.const_expr(is_fp16):
                    _shared_increment_if_equal(
                        sLowRow.iterator + self._histogram_bin(middle),
                        high,
                        threshold,
                    )
                else:
                    histogram_slot = self._histogram_bin(middle)
                    if high != threshold:
                        histogram_slot = cutlass.Int32(self.histogram_group_size)
                    cute.arch.atomic_add(
                        (sLowRow.iterator + histogram_slot).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                equal_bits = cute.arch.vote_ballot_sync(high == threshold)
                selected_bits = cutlass.Uint32(
                    cute.arch.vote_ballot_sync(high > threshold)
                )
                if lane_idx == cutlass.Int32(0):
                    sCandidateRow[word_idx] = equal_bits
                    sSelectedRow[word_idx] = selected_bits
            if cutlass.const_expr(track_range):
                self._fold_bucket_range(sStateRow, lane_idx, trip_min, trip_max)

        # The remaining words (fewer than ``word_unroll`` full words plus the
        # words holding the range end and the forced frontier) keep the
        # checked per-word classification.  Load indices are clamped into the
        # ranked range; lanes past it only feed the ballots.
        for word_base in range(
            full_groups * cutlass.Int32(word_unroll)
            + warp_in_group * cutlass.Int32(word_unroll),
            bitmap_words,
            group_warps * word_unroll,
        ):
            keys = []
            for item in cutlass.range_constexpr(word_unroll):
                load_block = (word_base + cutlass.Int32(item)) * cutlass.Int32(
                    32
                ) + lane_idx
                if load_block >= eligible_end:
                    load_block = eligible_end - cutlass.Int32(1)
                keys.append(self._load_ordered_key(mScoreRow, load_block))
            tail_min = cutlass.Uint32(0xFFFFFFFF)
            tail_max = cutlass.Uint32(0)
            for item in cutlass.range_constexpr(word_unroll):
                word_idx = word_base + cutlass.Int32(item)
                block_id = word_idx * cutlass.Int32(32) + lane_idx
                is_equal = cutlass.Boolean(False)
                # The extra lane at ``eligible_end`` is the forced frontier.
                is_selected = block_id == eligible_end
                if block_id >= eligible_begin and block_id < eligible_end:
                    high = self._radix_bin(keys[item], 0, is_fp16)
                    is_selected = high > threshold
                    is_equal = high == threshold
                    if is_equal:
                        middle = self._radix_bin(keys[item], 1, is_fp16)
                        cute.arch.atomic_add(
                            (sLowRow.iterator + self._histogram_bin(middle)).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                        if cutlass.const_expr(track_range):
                            if keys[item] < tail_min:
                                tail_min = keys[item]
                            if keys[item] > tail_max:
                                tail_max = keys[item]
                equal_bits = cute.arch.vote_ballot_sync(is_equal)
                selected_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_selected))
                if lane_idx == cutlass.Int32(0) and word_idx < bitmap_words:
                    sCandidateRow[word_idx] = equal_bits
                    sSelectedRow[word_idx] = selected_bits
            if cutlass.const_expr(track_range):
                self._fold_bucket_range(sStateRow, lane_idx, tail_min, tail_max)
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _partition_bitmap_step(
        self,
        step: cutlass.Constexpr[int],
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        sTieKeys: Optional[cute.Tensor] = None,
        sTieIds: Optional[cute.Tensor] = None,
    ):
        """Refine the retained prefix bitmap by radix digit ``step`` (0, 1 or 2)."""

        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        is_fp16 = cutlass.const_expr(mTopkScore.element_type == cutlass.Float16)
        bitmap_words = cute.ceil_div(eligible_end, cute.arch.WARP_SIZE)
        sCandidateRow = sCandidateBitmap[(q_in_pair, None)]
        sSelectedRow = sSelectedBitmap[(q_in_pair, None)]
        sLowRow = sLowHistogram[(q_in_pair, None)]
        sStateRow = sState[(q_in_pair, None)]
        threshold = sStateRow[int(TopkStateSm100.RadixLow)]
        if cutlass.const_expr(step == 0):
            threshold = sStateRow[int(TopkStateSm100.RadixHigh)]
        elif cutlass.const_expr(step == 1):
            threshold = sStateRow[int(TopkStateSm100.RadixMiddle)]
        elif cutlass.const_expr(step == 2):
            threshold = sStateRow[int(TopkStateSm100.RadixLower)]
        mScoreRow = self._score_row(mTopkScore, q_global)

        # Only the previous digit's threshold bucket remains: each thread owns
        # whole bitmap words and visits just their set bits.
        for word_idx in range(group_tidx, bitmap_words, self.threads_per_q):
            candidate_bits = cutlass.Uint32(sCandidateRow[word_idx])
            equal_bits = cutlass.Uint32(0)
            selected_bits = cutlass.Uint32(0)
            while candidate_bits != cutlass.Uint32(0):
                lowest_bit = candidate_bits & (cutlass.Uint32(0) - candidate_bits)
                bit_idx = cutlass.Int32(cute.arch.bfind(lowest_bit))
                block_id = word_idx * cutlass.Int32(32) + bit_idx
                key = self._load_ordered_key(mScoreRow, block_id)
                digit = self._radix_bin(key, step, is_fp16)
                # Independent predicated updates; only the tie bucket's
                # next-digit deposit stays behind a branch.
                is_tied = digit == threshold
                if digit > threshold:
                    selected_bits = selected_bits | lowest_bit
                if is_tied:
                    equal_bits = equal_bits | lowest_bit
                if is_tied:
                    if cutlass.const_expr(
                        step < 3 and mTopkScore.element_type == cutlass.Float32
                    ):
                        if cutlass.const_expr(sTieKeys is not None):
                            # Record the step-1 tie bucket for the exact
                            # one-warp rank; overflow keeps the radix path.
                            tie_slot = cute.arch.atomic_add(
                                (
                                    sStateRow.iterator + int(TopkStateSm100.TieCount)
                                ).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            if tie_slot < cutlass.Int32(self.tie_capacity):
                                sTieKeys[(q_in_pair, tie_slot)] = self._radix_bin(
                                    key, 4, is_fp16
                                )
                                sTieIds[(q_in_pair, tie_slot)] = block_id
                        next_bin = self._radix_bin(key, step + 1, is_fp16)
                        cute.arch.atomic_add(
                            (sLowRow.iterator + self._histogram_bin(next_bin)).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                candidate_bits = candidate_bits ^ lowest_bit
            sCandidateRow[word_idx] = equal_bits
            selected = cutlass.Uint32(sSelectedRow[word_idx])
            sSelectedRow[word_idx] = selected | selected_bits
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _rank_tied_candidates(
        self,
        sTieKeys: cute.Tensor,
        sTieIds: cute.Tensor,
        sState: cute.Tensor,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        tie_count: cutlass.Int32,
    ):
        """Find the exact threshold of a one-warp FP32 step-1 tie bucket.

        Every listed block shares the step-0/1 key prefix, so its remaining
        key bits order the bucket exactly.  The unique lowest-id member of the
        threshold value's tie group publishes that value and the final
        strictly-greater count; the finalize pass then keeps lower-id ties.
        """

        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        sStateRow = sState[(q_in_pair, None)]
        if group_tidx < tie_count:
            found = sStateRow[int(TopkStateSm100.Found)]
            need = cutlass.Int32(self.search_need) - found
            my_key = sTieKeys[(q_in_pair, group_tidx)]
            my_id = sTieIds[(q_in_pair, group_tidx)]
            greater = cutlass.Int32(0)
            equal = cutlass.Int32(0)
            earlier_equal = cutlass.Int32(0)
            for other in range(tie_count):
                other_key = sTieKeys[(q_in_pair, other)]
                other_id = sTieIds[(q_in_pair, other)]
                if other_key > my_key:
                    greater = greater + cutlass.Int32(1)
                if other_key == my_key:
                    equal = equal + cutlass.Int32(1)
                    if other_id < my_id:
                        earlier_equal = earlier_equal + cutlass.Int32(1)
            if (
                greater < need
                and greater + equal >= need
                and earlier_equal == cutlass.Int32(0)
            ):
                sStateRow[int(TopkStateSm100.RadixLow)] = my_key
                sStateRow[int(TopkStateSm100.FinalFound)] = found + greater
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _rank_and_mark_tied(
        self,
        sTieKeys: cute.Tensor,
        sTieIds: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sState: cute.Tensor,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        tie_count: cutlass.Int32,
    ):
        """Select the winners of a one-warp FP32 step-1 tie bucket directly.

        Every listed block shares the step-0/1 key prefix, so its remaining
        key bits order the bucket exactly. A member whose rank (key
        descending, block id ascending) is below ``need - Found`` joins the
        selected plane, so the compaction that follows reads no key.
        """

        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        sStateRow = sState[(q_in_pair, None)]
        sSelectedRow = sSelectedBitmap[(q_in_pair, None)]
        if group_tidx < tie_count:
            quota = cutlass.Int32(self.need) - sStateRow[int(TopkStateSm100.Found)]
            my_key = sTieKeys[(q_in_pair, group_tidx)]
            my_id = sTieIds[(q_in_pair, group_tidx)]
            rank = cutlass.Int32(0)
            for other in range(tie_count):
                other_key = sTieKeys[(q_in_pair, other)]
                other_id = sTieIds[(q_in_pair, other)]
                if other_key > my_key:
                    rank = rank + cutlass.Int32(1)
                if other_key == my_key:
                    if other_id < my_id:
                        rank = rank + cutlass.Int32(1)
            if rank < quota:
                _shared_or_b32(
                    sSelectedRow.iterator + my_id // cutlass.Int32(32),
                    cutlass.Uint32(1) << cutlass.Uint32(my_id % cutlass.Int32(32)),
                )
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _finalize_last_radix_step(
        self,
        step: cutlass.Constexpr[int],
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sWarpSums: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_end: cutlass.Int32,
        tidx: cutlass.Int32,
        all_equal: cutlass.Constexpr[bool] = False,
        strict_only: cutlass.Constexpr[bool] = False,
    ):
        """Fuse the terminal radix refinement with ordered bitmap compaction.

        ``all_equal``: every remaining candidate holds the threshold key and
        ``Found`` counts the keys above it, so the candidate bits are the
        equal bits and no key is reloaded. ``strict_only``: the selected
        plane already holds every winner; the candidate plane is ignored.
        """

        q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        visible_blocks = eligible_end + cutlass.Int32(1)
        bitmap_words = cute.ceil_div(visible_blocks, 32)
        ranking_words = cute.ceil_div(eligible_end, 32)
        is_fp16 = cutlass.const_expr(mTopkScore.element_type == cutlass.Float16)
        sCandidateRow = sCandidateBitmap[(q_in_pair, None)]
        sSelectedRow = sSelectedBitmap[(q_in_pair, None)]
        sOutputRow = sOutput[(q_in_pair, None)]
        sStateRow = sState[(q_in_pair, None)]
        threshold = sStateRow[int(TopkStateSm100.RadixLow)]
        if cutlass.const_expr(step == 1):
            threshold = sStateRow[int(TopkStateSm100.RadixMiddle)]
        elif cutlass.const_expr(step == 2):
            threshold = sStateRow[int(TopkStateSm100.RadixLower)]
        mScoreRow = self._score_row(mTopkScore, q_global)

        # Each thread owns ``words_per_thread`` consecutive words of both
        # planes, so the query group covers at least ``max_kv_blocks`` bits
        # and the group scan runs in ascending block order.
        words_per_thread = cutlass.const_expr(self.words_per_thread)
        word_base = group_tidx * cutlass.Int32(words_per_thread)
        equal_words = [cutlass.Uint32(0) for _ in range(words_per_thread)]
        strict_words = [cutlass.Uint32(0) for _ in range(words_per_thread)]
        equal_count = cutlass.Int32(0)
        strict_count = cutlass.Int32(0)
        for word_item in cutlass.range_constexpr(words_per_thread):
            word_idx = word_base + cutlass.Int32(word_item)
            candidate_bits = cutlass.Uint32(0)
            if word_idx < bitmap_words:
                strict_words[word_item] = cutlass.Uint32(sSelectedRow[word_idx])
                if cutlass.const_expr(self.init_blocks > 0 or self.local_blocks > 1):
                    # Forced blocks join the frontier's selected bits.
                    strict_words[word_item] = strict_words[word_item] | _forced_word_bits(
                        word_idx, eligible_end, self.init_blocks, self.local_blocks
                    )
            if word_idx < ranking_words:
                candidate_bits = cutlass.Uint32(sCandidateRow[word_idx])
            if cutlass.const_expr(all_equal):
                # Every candidate equals the threshold key: no reload.
                equal_words[word_item] = candidate_bits
            elif cutlass.const_expr(strict_only):
                pass
            else:
                selected_bits = cutlass.Uint32(0)
                while candidate_bits != cutlass.Uint32(0):
                    lowest_bit = candidate_bits & (cutlass.Uint32(0) - candidate_bits)
                    bit_idx = cutlass.Int32(cute.arch.bfind(lowest_bit))
                    block_id = word_idx * cutlass.Int32(32) + bit_idx
                    key = self._load_ordered_key(mScoreRow, block_id)
                    digit = self._radix_bin(key, step, is_fp16)
                    if digit > threshold:
                        selected_bits = selected_bits | lowest_bit
                    elif digit == threshold:
                        equal_words[word_item] = equal_words[word_item] | lowest_bit
                    candidate_bits = candidate_bits ^ lowest_bit
                strict_words[word_item] = strict_words[word_item] | selected_bits
            equal_count = equal_count + cutlass.Int32(
                cute.arch.popc(equal_words[word_item])
            )
            strict_count = strict_count + cutlass.Int32(
                cute.arch.popc(strict_words[word_item])
            )
        # Equal bits lie in the ranked range [0, eligible_end), at most 65535
        # blocks, and at most 128 strict bits are set, so the packed 16-bit
        # lanes cannot carry into one another during the query-group-wide
        # addition.
        packed_count = (strict_count << cutlass.Int32(16)) | equal_count
        inclusive = cutlass.Int32(0)
        if cutlass.const_expr(
            self.q_per_cta == 1 and self.bitmap_words < self.threads_per_q
        ):
            if group_tidx < cutlass.Int32(self.bitmap_words):
                inclusive = self._partial_group_scan_inclusive(
                    packed_count,
                    sWarpSums,
                    group_tidx,
                    self.bitmap_words,
                )
        else:
            inclusive = self._q_group_scan_inclusive(
                packed_count,
                sWarpSums,
                q_in_pair,
                group_tidx,
            )
        strict_before = (inclusive >> cutlass.Int32(16)) - strict_count
        equal_before = (inclusive & cutlass.Int32(0xFFFF)) - equal_count
        found_field = cutlass.const_expr(
            int(TopkStateSm100.FinalFound)
            if step == 4 and not all_equal
            else int(TopkStateSm100.Found)
        )
        needed = cutlass.Int32(0)
        if cutlass.const_expr(not strict_only):
            needed = cutlass.Int32(self.need) - sStateRow[found_field]
        chosen_equal_before = equal_before
        if chosen_equal_before > needed:
            chosen_equal_before = needed
        output_slot = strict_before + chosen_equal_before
        tie_rank = equal_before

        for word_item in cutlass.range_constexpr(words_per_thread):
            equal_bits = equal_words[word_item]
            strict_bits = strict_words[word_item]
            word_idx = word_base + cutlass.Int32(word_item)
            chosen_bits = cutlass.Uint32(0)
            if equal_bits != cutlass.Uint32(0):
                word_equal_count = cutlass.Int32(cute.arch.popc(equal_bits))
                remaining = needed - tie_rank
                if remaining >= word_equal_count:
                    chosen_bits = equal_bits
                elif remaining > cutlass.Int32(0):
                    # The quota-crossing word has another set bit after the
                    # cutoff, so ``last_bit + 1`` is strictly below 32.
                    last_bit = _find_nth_set_bit(equal_bits, remaining)
                    low_mask = (
                        cutlass.Uint32(1) << (last_bit + cutlass.Uint32(1))
                    ) - cutlass.Uint32(1)
                    chosen_bits = equal_bits & low_mask
                tie_rank = tie_rank + word_equal_count
            selected_bits = strict_bits | chosen_bits
            while selected_bits != cutlass.Uint32(0):
                lowest_bit = selected_bits & (cutlass.Uint32(0) - selected_bits)
                bit_idx = cutlass.Int32(cute.arch.bfind(lowest_bit))
                sOutputRow[output_slot] = word_idx * cutlass.Int32(32) + bit_idx
                output_slot = output_slot + cutlass.Int32(1)
                selected_bits = selected_bits ^ lowest_bit
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _record_bitmap_thresholds(
        self,
        step: cutlass.Constexpr[int],
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
        num_bins: cutlass.Constexpr[int],
        clear_after: cutlass.Constexpr[bool],
    ):
        """Record a radix threshold and its exact strictly-greater count."""

        q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        sStateRow = sState[(q_in_pair, None)]
        found_before = sStateRow[int(TopkStateSm100.Found)]
        need = cutlass.Int32(self.need) - found_before
        if need < cutlass.Int32(1):
            need = cutlass.Int32(1)
        self._find_radix_threshold_pair(
            sHistogram,
            sWarpSums,
            sState,
            step,
            found_before,
            need,
            q_in_pair,
            group_tidx,
            num_bins,
            clear_after,
        )
        # Publishes the unique writer's state update and completes any
        # low-histogram clears before the next partition starts depositing.
        self._q_group_barrier(q_in_pair)

    @cute.jit
    def _full_high_digit(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sHighHistogram: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Radix digit 0 over every eligible score: histogram, threshold, partition."""

        self._build_full_histogram(
            0,
            mTopkScore,
            sHighHistogram,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
        )
        self._record_bitmap_thresholds(
            0,
            sHighHistogram,
            sWarpSums,
            sState,
            tidx,
            self.num_bins,
            False,
        )
        self._partition_high_to_bitmap(
            mTopkScore,
            sCandidateBitmap,
            sSelectedBitmap,
            sLowHistogram,
            sState,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
        )

    @cute.jit
    def _word_max_pass(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_end: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Store the ordered maximum key of every ranked 32-block word.

        One streaming pass with no shared atomics: each lane folds two
        16-byte vectors and four lanes fold one word. Scores past
        ``eligible_end`` (the frontier and beyond) are never read. The
        candidate plane of every ranked word receives the bits of its blocks
        that equal the word's maximum (``_word_max_bound`` keeps them for the
        words that peak at the row maximum); the rest of both bitmap planes
        is zeroed on the way.
        """

        warp_idx = tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        group_warps = cutlass.const_expr(self.threads_per_q // cute.arch.WARP_SIZE)
        sWordMax = self._word_max
        sCandidateRow = sCandidateBitmap[(0, None)]
        sSelectedRow = sSelectedBitmap[(0, None)]
        bitmap_words = cute.ceil_div(eligible_end + cutlass.Int32(1), 32)
        ranked_words = cute.ceil_div(eligible_end, 32)
        # Solo CTAs (one per SM, latency-bound rows) keep the plain stream;
        # the other one-row CTAs (several rows per SM, bandwidth-bound) also
        # record each word's equal-to-maximum bits.
        word_peaks = cutlass.const_expr(not self.solo_row)
        for word_idx in range(tidx, bitmap_words, self.threads_per_q):
            if cutlass.const_expr(word_peaks):
                if word_idx >= ranked_words:
                    sCandidateRow[word_idx] = cutlass.Int32(0)
            else:
                sCandidateRow[word_idx] = cutlass.Int32(0)
            sSelectedRow[word_idx] = cutlass.Int32(0)
        sWordList = self._word_list
        if tidx == cutlass.Int32(0):
            # The reaching-word list of ``_bounded_candidates`` starts empty
            # (this pass's closing barrier publishes it).
            sWordList[self.bitmap_words] = cutlass.Int32(0)
        mScoreRow = mTopkScore[(q_global, None)]
        row_address = _global_address(mScoreRow.iterator)
        full_vectors = eligible_end // cutlass.Int32(4)
        vector_end = ranked_words * cutlass.Int32(8)
        neg_inf = cutlass.Float32(-float("inf"))
        # ``word_max_batch`` warp strides per trip: every lane issues all of
        # its trip's vector loads before folding any of them.
        batch = cutlass.const_expr(self.word_max_batch)
        warp_stride = cutlass.const_expr(group_warps * 64)
        for warp_vector in range(
            cute.arch.make_warp_uniform(warp_idx * cutlass.Int32(64)),
            vector_end,
            warp_stride * batch,
        ):
            loaded = []
            for sub in cutlass.range_constexpr(batch):
                vector_a = (
                    warp_vector
                    + cutlass.Int32(sub * warp_stride)
                    + lane_idx * cutlass.Int32(2)
                )
                vector_b = vector_a + cutlass.Int32(1)
                valid_a = cutlass.Int32(0)
                if vector_a < full_vectors:
                    valid_a = cutlass.Int32(1)
                valid_b = cutlass.Int32(0)
                if vector_b < full_vectors:
                    valid_b = cutlass.Int32(1)
                words_a = _load_global_v4_b32_if(
                    row_address + cutlass.Int64(vector_a) * cutlass.Int64(16), valid_a
                )
                words_b = _load_global_v4_b32_if(
                    row_address + cutlass.Int64(vector_b) * cutlass.Int64(16), valid_b
                )
                loaded.append((vector_a, vector_b, valid_a, valid_b, words_a, words_b))
            for sub in cutlass.range_constexpr(batch):
                vector_a, vector_b, valid_a, valid_b, words_a, words_b = loaded[sub]
                max_a = _fmax3(
                    _uint32_as_float(words_a[0]),
                    _uint32_as_float(words_a[1]),
                    cute.arch.fmax(
                        _uint32_as_float(words_a[2]), _uint32_as_float(words_a[3])
                    ),
                )
                max_b = _fmax3(
                    _uint32_as_float(words_b[0]),
                    _uint32_as_float(words_b[1]),
                    cute.arch.fmax(
                        _uint32_as_float(words_b[2]), _uint32_as_float(words_b[3])
                    ),
                )
                if valid_a == cutlass.Int32(0):
                    max_a = neg_inf
                if valid_b == cutlass.Int32(0):
                    max_b = neg_inf
                word_max = cute.arch.fmax(max_a, max_b)
                # The sub-vector tail of the ranked range folds into its word.
                if vector_a == full_vectors or vector_b == full_vectors:
                    for item in cutlass.range_constexpr(3):
                        tail_id = full_vectors * cutlass.Int32(4) + cutlass.Int32(item)
                        if tail_id < eligible_end:
                            word_max = cute.arch.fmax(word_max, mScoreRow[tail_id])
                lane_max = word_max
                eq_bits = cutlass.Uint32(0)
                if cutlass.const_expr(word_peaks):
                    # This lane's blocks [8 * (lane % 4), +8) of the word that
                    # equal the lane's own maximum (FP32 equality: -0.0 matches
                    # +0.0, as their shared ordered key); they are the word's
                    # equal-to-maximum blocks when the lane maximum is the word's.
                    if valid_a != cutlass.Int32(0):
                        for item in cutlass.range_constexpr(4):
                            if _uint32_as_float(words_a[item]) == lane_max:
                                eq_bits = eq_bits | cutlass.Uint32(1 << item)
                    if valid_b != cutlass.Int32(0):
                        for item in cutlass.range_constexpr(4):
                            if _uint32_as_float(words_b[item]) == lane_max:
                                eq_bits = eq_bits | cutlass.Uint32(1 << (4 + item))
                    if vector_a == full_vectors or vector_b == full_vectors:
                        for item in cutlass.range_constexpr(3):
                            tail_id = full_vectors * cutlass.Int32(4) + cutlass.Int32(item)
                            if tail_id < eligible_end:
                                if mScoreRow[tail_id] == lane_max:
                                    eq_bits = eq_bits | (
                                        cutlass.Uint32(1)
                                        << cutlass.Uint32(tail_id - vector_a * cutlass.Int32(4))
                                    )
                word_max = cute.arch.fmax(
                    word_max,
                    _uint32_as_float(_shfl_bfly_u32(_float_as_uint32(word_max), 1)),
                )
                word_max = cute.arch.fmax(
                    word_max,
                    _uint32_as_float(_shfl_bfly_u32(_float_as_uint32(word_max), 2)),
                )
                if cutlass.const_expr(word_peaks):
                    if lane_max != word_max:
                        eq_bits = cutlass.Uint32(0)
                    eq_bits = eq_bits << cutlass.Uint32(
                        (lane_idx % cutlass.Int32(4)) * cutlass.Int32(8)
                    )
                    eq_bits = eq_bits | _shfl_bfly_u32(eq_bits, 1)
                    eq_bits = eq_bits | _shfl_bfly_u32(eq_bits, 2)
                word_idx = vector_a // cutlass.Int32(8)
                if lane_idx % cutlass.Int32(4) == cutlass.Int32(0) and word_idx < ranked_words:
                    sWordMax[word_idx] = self._ordered_fp32(word_max)
                    if cutlass.const_expr(word_peaks):
                        sCandidateRow[word_idx] = eq_bits
        cute.arch.sync_threads()

    @cute.jit
    def _word_max_bound(
        self,
        sCandidateBitmap: cute.Tensor,
        sHighHistogram: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sState: cute.Tensor,
        eligible_end: cutlass.Int32,
        tidx: cutlass.Int32,
    ) -> cutlass.Uint32:
        """A key at most the need-th largest word maximum (digits 0 and 1).

        The words whose maximum reaches the returned key hold at least
        ``need`` distinct scores at or above it, so the row's need-th
        largest score does too: every selected score reaches the key. Both
        digit histograms are left cleared and ``Found`` reset for the
        selection that follows. The row maximum (``BucketMax``) and the
        number of words that peak at it (``TopWords``) are published; the
        candidate plane keeps the equal-to-maximum bits of those words only.
        """

        sWordMax = self._word_max
        sHighRow = sHighHistogram[(0, None)]
        sLowRow = sLowHistogram[(0, None)]
        sStateRow = sState[(0, None)]
        sCandidateRow = sCandidateBitmap[(0, None)]
        lane_idx = tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        ranked_words = cute.ceil_div(eligible_end, 32)
        # Non-solo one-row CTAs recorded each word's equal-to-maximum bits
        # (``_word_max_pass``); the candidate plane keeps those of the words
        # that peak at the row maximum.
        word_peaks = cutlass.const_expr(not self.solo_row)
        row_max = cutlass.Uint32(0)
        for word_idx in range(tidx, ranked_words, self.threads_per_q):
            key = sWordMax[word_idx]
            cute.arch.atomic_add(
                (
                    sHighRow.iterator
                    + self._histogram_bin(self._radix_bin(key, 0, False))
                ).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
            if key > row_max:
                row_max = key
        row_max = _warp_max_u32(row_max)
        if lane_idx == cutlass.Int32(0):
            _shared_max_u32(sStateRow.iterator + int(TopkStateSm100.BucketMax), row_max)
        cute.arch.sync_threads()
        self._find_radix_threshold_pair(
            sHighHistogram,
            sWarpSums,
            sState,
            0,
            cutlass.Int32(0),
            cutlass.Int32(self.search_need),
            cutlass.Int32(0),
            tidx,
            self.num_bins,
            True,
        )
        cute.arch.sync_threads()
        high = sStateRow[int(TopkStateSm100.RadixHigh)]
        above = sStateRow[int(TopkStateSm100.Found)]
        top_key = cutlass.Uint32(sStateRow[int(TopkStateSm100.BucketMax)])
        top_words = cutlass.Int32(0)
        for word_idx in range(tidx, ranked_words, self.threads_per_q):
            key = sWordMax[word_idx]
            if self._radix_bin(key, 0, False) == high:
                cute.arch.atomic_add(
                    (
                        sLowRow.iterator
                        + self._histogram_bin(self._radix_bin(key, 1, False))
                    ).llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
            if key == top_key:
                top_words = top_words + cutlass.Int32(1)
            if cutlass.const_expr(word_peaks):
                if key != top_key:
                    sCandidateRow[word_idx] = cutlass.Int32(0)
        top_words = _warp_sum_s32(top_words)
        if lane_idx == cutlass.Int32(0):
            if top_words > cutlass.Int32(0):
                cute.arch.atomic_add(
                    (sStateRow.iterator + int(TopkStateSm100.TopWords)).llvm_ptr,
                    top_words,
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_threads()
        self._find_radix_threshold_pair(
            sLowHistogram,
            sWarpSums,
            sState,
            1,
            above,
            cutlass.Int32(self.search_need) - above,
            cutlass.Int32(0),
            tidx,
            self.low_num_bins,
            True,
        )
        cute.arch.sync_threads()
        middle = sStateRow[int(TopkStateSm100.RadixMiddle)]
        bound_key = (cutlass.Uint32(high) << cutlass.Uint32(21)) | (
            cutlass.Uint32(middle) << cutlass.Uint32(13)
        )
        # Every thread read the digits above; the candidate pass's closing
        # barrier publishes the reset before the selection reads ``Found``.
        if tidx == cutlass.Int32(0):
            sStateRow[int(TopkStateSm100.Found)] = cutlass.Int32(0)
        return bound_key

    @cute.jit
    def _bounded_candidates(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sHighHistogram: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        bound_key: cutlass.Uint32,
        tidx: cutlass.Int32,
    ):
        """Candidate bits and digit-0 histogram of the scores reaching the bound.

        Only words whose maximum reaches ``bound_key`` are read (one warp per
        word, a lane per block); every other word keeps its zeroed bits. The
        reaching words are first listed (ballot, one shared counter), then
        every warp of the row reads its share of the list, so rows whose
        reaching words cluster (trends, hot runs) spread them over all warps
        instead of a few warps' windows. Each listed word is read by exactly
        one warp and the histogram counts commute, so the list order (the
        counter's arrival order) never changes the result. The forced
        frontier joins the selected plane. Every trip folds its candidates'
        key range (minimum, maximum) into the row's bucket range.
        """

        warp_idx = tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        group_warps = cutlass.const_expr(self.threads_per_q // cute.arch.WARP_SIZE)
        sWordMax = self._word_max
        sWordList = self._word_list
        sCandidateRow = sCandidateBitmap[(0, None)]
        sSelectedRow = sSelectedBitmap[(0, None)]
        sHighRow = sHighHistogram[(0, None)]
        sStateRow = sState[(0, None)]
        mScoreRow = mTopkScore[(q_global, None)]
        row_address = _global_address(mScoreRow.iterator)
        ranked_words = cute.ceil_div(eligible_end, 32)
        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        for word_base in range(
            cute.arch.make_warp_uniform(warp_idx * cutlass.Int32(32)),
            ranked_words,
            group_warps * 32,
        ):
            word_idx = word_base + lane_idx
            reaches = cutlass.Boolean(False)
            if word_idx < ranked_words:
                reaches = sWordMax[word_idx] >= bound_key
            ballot = cutlass.Uint32(cute.arch.vote_ballot_sync(reaches))
            if ballot != cutlass.Uint32(0):
                slot_base = cutlass.Int32(0)
                if lane_idx == cutlass.Int32(0):
                    slot_base = cute.arch.atomic_add(
                        (sWordList.iterator + self.bitmap_words).llvm_ptr,
                        cutlass.Int32(cute.arch.popc(ballot)),
                        sem="relaxed",
                        scope="cta",
                    )
                slot_base = cute.arch.shuffle_sync(slot_base, 0)
                if reaches:
                    sWordList[
                        slot_base + cutlass.Int32(cute.arch.popc(ballot & lt_mask))
                    ] = word_idx
        cute.arch.sync_threads()
        listed = sWordList[self.bitmap_words]
        batch = cutlass.const_expr(BOUNDED_WORD_BATCH)
        for item_base in range(
            cute.arch.make_warp_uniform(warp_idx * cutlass.Int32(batch)),
            listed,
            group_warps * batch,
        ):
            # Up to ``BOUNDED_WORD_BATCH`` listed words per trip: every lane
            # loads its block of each before classifying any, so the trip
            # costs one L2 round trip. The trip's words are warp-uniform.
            picked = []
            for item in cutlass.range_constexpr(batch):
                slot = item_base + cutlass.Int32(item)
                has_word = cutlass.Int32(0)
                word = cutlass.Int32(0)
                if slot < listed:
                    has_word = cutlass.Int32(1)
                    word = sWordList[slot]
                block_id = word * cutlass.Int32(32) + lane_idx
                valid = cutlass.Int32(0)
                if has_word != cutlass.Int32(0):
                    if block_id >= eligible_begin and block_id < eligible_end:
                        valid = cutlass.Int32(1)
                bits = _load_global_b32_if(
                    row_address + cutlass.Int64(block_id) * cutlass.Int64(4),
                    valid,
                )
                picked.append((word, has_word, valid, bits))
            trip_min = cutlass.Uint32(0xFFFFFFFF)
            trip_max = cutlass.Uint32(0)
            for item in cutlass.range_constexpr(batch):
                word, has_word, valid, bits = picked[item]
                is_candidate = cutlass.Boolean(False)
                if valid != cutlass.Int32(0):
                    key = self._ordered_fp32_bits(bits)
                    if key >= bound_key:
                        is_candidate = cutlass.Boolean(True)
                        cute.arch.atomic_add(
                            (
                                sHighRow.iterator
                                + self._histogram_bin(self._radix_bin(key, 0, False))
                            ).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                        if key < trip_min:
                            trip_min = key
                        if key > trip_max:
                            trip_max = key
                candidate_bits = cute.arch.vote_ballot_sync(is_candidate)
                if lane_idx == cutlass.Int32(0) and has_word != cutlass.Int32(0):
                    sCandidateRow[word] = candidate_bits
            self._fold_bucket_range(sStateRow, lane_idx, trip_min, trip_max)
        if tidx == cutlass.Int32(0):
            # The frontier's word was zeroed by the word-maximum pass and no
            # other thread writes the selected plane here.
            sSelectedRow[eligible_end // cutlass.Int32(32)] = cutlass.Int32(1) << (
                eligible_end % cutlass.Int32(32)
            )
        cute.arch.sync_threads()

    @cute.jit
    def _peak_candidates(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Candidate bits of the ranked blocks equal to the row maximum.

        The words whose maximum is the row maximum (``BucketMax``) are listed
        (ballot, one shared counter) and every warp reads its share of them,
        a lane per block and ``BOUNDED_WORD_BATCH`` words per L2 round trip;
        every other word keeps the zero bits the word-maximum pass left. The
        list order never changes a word's bits.
        """

        warp_idx = tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        group_warps = cutlass.const_expr(self.threads_per_q // cute.arch.WARP_SIZE)
        sWordMax = self._word_max
        sWordList = self._word_list
        sCandidateRow = sCandidateBitmap[(0, None)]
        sStateRow = sState[(0, None)]
        top_key = cutlass.Uint32(sStateRow[int(TopkStateSm100.BucketMax)])
        mScoreRow = mTopkScore[(q_global, None)]
        row_address = _global_address(mScoreRow.iterator)
        ranked_words = cute.ceil_div(eligible_end, 32)
        lt_mask = cutlass.Uint32(cute.arch.lanemask_lt())
        for word_base in range(
            cute.arch.make_warp_uniform(warp_idx * cutlass.Int32(32)),
            ranked_words,
            group_warps * 32,
        ):
            word_idx = word_base + lane_idx
            peaks = cutlass.Boolean(False)
            if word_idx < ranked_words:
                peaks = sWordMax[word_idx] == top_key
            ballot = cutlass.Uint32(cute.arch.vote_ballot_sync(peaks))
            if ballot != cutlass.Uint32(0):
                slot_base = cutlass.Int32(0)
                if lane_idx == cutlass.Int32(0):
                    slot_base = cute.arch.atomic_add(
                        (sWordList.iterator + self.bitmap_words).llvm_ptr,
                        cutlass.Int32(cute.arch.popc(ballot)),
                        sem="relaxed",
                        scope="cta",
                    )
                slot_base = cute.arch.shuffle_sync(slot_base, 0)
                if peaks:
                    sWordList[
                        slot_base + cutlass.Int32(cute.arch.popc(ballot & lt_mask))
                    ] = word_idx
        cute.arch.sync_threads()
        listed = sWordList[self.bitmap_words]
        batch = cutlass.const_expr(BOUNDED_WORD_BATCH)
        for item_base in range(
            cute.arch.make_warp_uniform(warp_idx * cutlass.Int32(batch)),
            listed,
            group_warps * batch,
        ):
            picked = []
            for item in cutlass.range_constexpr(batch):
                slot = item_base + cutlass.Int32(item)
                has_word = cutlass.Int32(0)
                word = cutlass.Int32(0)
                if slot < listed:
                    has_word = cutlass.Int32(1)
                    word = sWordList[slot]
                block_id = word * cutlass.Int32(32) + lane_idx
                valid = cutlass.Int32(0)
                if has_word != cutlass.Int32(0):
                    if block_id >= eligible_begin and block_id < eligible_end:
                        valid = cutlass.Int32(1)
                bits = _load_global_b32_if(
                    row_address + cutlass.Int64(block_id) * cutlass.Int64(4),
                    valid,
                )
                picked.append((word, has_word, valid, bits))
            for item in cutlass.range_constexpr(batch):
                word, has_word, valid, bits = picked[item]
                is_peak = cutlass.Boolean(False)
                if valid != cutlass.Int32(0):
                    if self._ordered_fp32_bits(bits) == top_key:
                        is_peak = cutlass.Boolean(True)
                peak_bits = cute.arch.vote_ballot_sync(is_peak)
                if lane_idx == cutlass.Int32(0) and has_word != cutlass.Int32(0):
                    sCandidateRow[word] = peak_bits

    @cute.jit
    def _fold_bucket_range(
        self,
        sStateRow: cute.Tensor,
        lane_idx: cutlass.Int32,
        lane_min: cutlass.Uint32,
        lane_max: cutlass.Uint32,
    ):
        """Fold one warp's retained-key range into the row's bucket range.

        Lanes without a retained key pass the empty range (all ones, zero);
        a warp whose lanes retained nothing leaves the row's range as is.
        """

        warp_min = _warp_min_u32(lane_min)
        warp_max = _warp_max_u32(lane_max)
        if lane_idx == cutlass.Int32(0):
            if warp_min <= warp_max:
                _shared_min_u32(
                    sStateRow.iterator + int(TopkStateSm100.BucketMin), warp_min
                )
                _shared_max_u32(
                    sStateRow.iterator + int(TopkStateSm100.BucketMax), warp_max
                )

    @cute.jit
    def _bucket_single_key(
        self, sState: cute.Tensor, q_in_pair: cutlass.Int32
    ) -> cutlass.Int32:
        """1 when every retained key of the row is one value (published
        range), else 0."""

        sStateRow = sState[(q_in_pair, None)]
        single = cutlass.Int32(0)
        if cutlass.Uint32(sStateRow[int(TopkStateSm100.BucketMin)]) == cutlass.Uint32(
            sStateRow[int(TopkStateSm100.BucketMax)]
        ):
            single = cutlass.Int32(1)
        return single

    @cute.jit
    def _select_full_topk(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sHighHistogram: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        sTieKeys: cute.Tensor,
        sTieIds: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Exact radix select over ``[eligible_begin, eligible_end)``.

        Digits 0-1 run for both dtypes (FP16 ends there); FP32 then either
        ranks a one-warp tie bucket or runs digits 2-3.  The last step is fused
        with the ordered compaction.

        One-row FP32 CTAs size the chain by the key range of the first
        retained set (the prefilter's candidates, else the high digit's
        threshold bucket): a set whose minimum equals its maximum holds one
        key, which is then the exact threshold with nothing retained above
        it, so the ordered compaction takes the lowest-id members directly
        and the remaining digits (none of which could split the set) are not
        run. Every such row computes the range; the result equals the full
        chain's bit for bit.
        """

        # Rows staged in shared memory keep the plain chain (cheap shared
        # reloads); the range exits serve rows read from global memory.
        track_range = cutlass.const_expr(
            self.q_per_cta == 1
            and mTopkScore.element_type == cutlass.Float32
            and self._staged_row is None
        )
        if cutlass.const_expr(self._word_max is not None):
            # Long rows: bound the threshold by the word maxima, then run the
            # high digit over the words that reach the bound only (the
            # branch is uniform: every thread holds the row's range).
            if cute.ceil_div(eligible_end, 32) >= cutlass.Int32(self.word_prefilter_min_words):
                self._word_max_pass(
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    q_global,
                    eligible_end,
                    tidx,
                )
                bound_key = self._word_max_bound(
                    sCandidateBitmap,
                    sHighHistogram,
                    sLowHistogram,
                    sWarpSums,
                    sState,
                    eligible_end,
                    tidx,
                )
                # The bound's closing barrier published the count of words
                # peaking at the row maximum (uniform branch).
                if sState[(q_in_pair, int(TopkStateSm100.TopWords))] < cutlass.Int32(
                    self.search_need
                ):
                    self._bounded_candidates(
                        mTopkScore,
                        sCandidateBitmap,
                        sSelectedBitmap,
                        sHighHistogram,
                        sState,
                        q_global,
                        eligible_begin,
                        eligible_end,
                        bound_key,
                        tidx,
                    )
                    # The candidate pass's closing barrier published the range.
                    if self._bucket_single_key(sState, q_in_pair) == cutlass.Int32(0):
                        self._record_bitmap_thresholds(
                            0,
                            sHighHistogram,
                            sWarpSums,
                            sState,
                            tidx,
                            self.num_bins,
                            False,
                        )
                        self._partition_bitmap_step(
                            0,
                            mTopkScore,
                            sCandidateBitmap,
                            sSelectedBitmap,
                            sLowHistogram,
                            sState,
                            q_global,
                            eligible_end,
                            q_in_pair,
                            tidx,
                        )
                else:
                    # The word-maximum bound's range collapsed: the
                    # search_need-th largest word maximum is the row maximum,
                    # so every selected key is that one key (key range 0, as
                    # in the warp-row and few-row selectors), nothing lies
                    # above it (``Found`` is 0) and the compaction keeps the
                    # lowest-id blocks holding it. Non-solo CTAs recorded
                    # those blocks in the word-maximum stream; solo CTAs
                    # (latency-bound stream) read the words holding it once.
                    # The retained range becomes that one key and the forced
                    # frontier joins the selected plane.
                    if cutlass.const_expr(self.solo_row):
                        self._peak_candidates(
                            mTopkScore,
                            sCandidateBitmap,
                            sState,
                            q_global,
                            eligible_begin,
                            eligible_end,
                            tidx,
                        )
                    if tidx == cutlass.Int32(0):
                        sState[(q_in_pair, int(TopkStateSm100.BucketMin))] = sState[
                            (q_in_pair, int(TopkStateSm100.BucketMax))
                        ]
                        sSelectedBitmap[(0, eligible_end // cutlass.Int32(32))] = (
                            cutlass.Int32(1) << (eligible_end % cutlass.Int32(32))
                        )
                    cute.arch.sync_threads()
            else:
                self._full_high_digit(
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    sHighHistogram,
                    sLowHistogram,
                    sWarpSums,
                    sState,
                    q_global,
                    eligible_begin,
                    eligible_end,
                    q_in_pair,
                    tidx,
                )
        else:
            self._full_high_digit(
                mTopkScore,
                sCandidateBitmap,
                sSelectedBitmap,
                sHighHistogram,
                sLowHistogram,
                sWarpSums,
                sState,
                q_global,
                eligible_begin,
                eligible_end,
                q_in_pair,
                tidx,
            )
        middle_num_bins = cutlass.const_expr(
            cute.arch.WARP_SIZE
            if mTopkScore.element_type == cutlass.Float16
            else self.low_num_bins
        )
        if cutlass.const_expr(track_range):
            # The range is read again here (no value carried across the
            # passes above): the barrier that closed the retained set's pass
            # published it and nothing writes it afterwards.
            if self._bucket_single_key(sState, q_in_pair) == cutlass.Int32(0):
                self._record_bitmap_thresholds(
                    1,
                    sLowHistogram,
                    sWarpSums,
                    sState,
                    tidx,
                    middle_num_bins,
                    True,
                )
                self._partition_bitmap_step(
                    1,
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    sLowHistogram,
                    sState,
                    q_global,
                    eligible_end,
                    q_in_pair,
                    tidx,
                    sTieKeys,
                    sTieIds,
                )
                # The step-1 barrier above published the tie-bucket size, so
                # the branch is uniform across this row's threads.
                tie_count = sState[(q_in_pair, int(TopkStateSm100.TieCount))]
                if tie_count <= cutlass.Int32(self.tie_capacity):
                    self._rank_and_mark_tied(
                        sTieKeys,
                        sTieIds,
                        sSelectedBitmap,
                        sState,
                        q_in_pair,
                        tidx,
                        tie_count,
                    )
                    self._finalize_last_radix_step(
                        4,
                        mTopkScore,
                        sCandidateBitmap,
                        sSelectedBitmap,
                        sWarpSums,
                        sOutput,
                        sState,
                        q_global,
                        eligible_end,
                        tidx,
                        False,
                        True,
                    )
                else:
                    self._fp32_radix_tail(
                        mTopkScore,
                        sCandidateBitmap,
                        sSelectedBitmap,
                        sLowHistogram,
                        sWarpSums,
                        sOutput,
                        sState,
                        q_global,
                        eligible_end,
                        tidx,
                    )
            else:
                # One key: it is the threshold, ``Found`` (published with
                # the retained set) counts the keys above it, and the
                # compaction keeps the lowest-id members.
                self._finalize_last_radix_step(
                    4,
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    sWarpSums,
                    sOutput,
                    sState,
                    q_global,
                    eligible_end,
                    tidx,
                    True,
                )
        else:
            self._record_bitmap_thresholds(
                1,
                sLowHistogram,
                sWarpSums,
                sState,
                tidx,
                middle_num_bins,
                mTopkScore.element_type == cutlass.Float32,
            )
            if cutlass.const_expr(mTopkScore.element_type == cutlass.Float32):
                tie_keys = None
                tie_ids = None
                if cutlass.const_expr(self.use_tie_rank):
                    tie_keys = sTieKeys
                    tie_ids = sTieIds
                self._partition_bitmap_step(
                    1,
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    sLowHistogram,
                    sState,
                    q_global,
                    eligible_end,
                    q_in_pair,
                    tidx,
                    tie_keys,
                    tie_ids,
                )
                if cutlass.const_expr(self.use_tie_rank):
                    # The step-1 barrier above published the tie-bucket size, so
                    # the branch is uniform across this row's threads.
                    tie_count = sState[(q_in_pair, int(TopkStateSm100.TieCount))]
                    if tie_count <= cutlass.Int32(self.tie_capacity):
                        self._rank_tied_candidates(
                            sTieKeys, sTieIds, sState, q_in_pair, tidx, tie_count
                        )
                        self._finalize_last_radix_step(
                            4,
                            mTopkScore,
                            sCandidateBitmap,
                            sSelectedBitmap,
                            sWarpSums,
                            sOutput,
                            sState,
                            q_global,
                            eligible_end,
                            tidx,
                        )
                    else:
                        self._fp32_radix_tail(
                            mTopkScore,
                            sCandidateBitmap,
                            sSelectedBitmap,
                            sLowHistogram,
                            sWarpSums,
                            sOutput,
                            sState,
                            q_global,
                            eligible_end,
                            tidx,
                        )
                else:
                    self._fp32_radix_tail(
                        mTopkScore,
                        sCandidateBitmap,
                        sSelectedBitmap,
                        sLowHistogram,
                        sWarpSums,
                        sOutput,
                        sState,
                        q_global,
                        eligible_end,
                        tidx,
                    )
            else:
                self._finalize_last_radix_step(
                    1,
                    mTopkScore,
                    sCandidateBitmap,
                    sSelectedBitmap,
                    sWarpSums,
                    sOutput,
                    sState,
                    q_global,
                    eligible_end,
                    tidx,
                )

    @cute.jit
    def _fp32_radix_tail(
        self,
        mTopkScore: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_end: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """FP32 radix steps 2-3 for step-1 tie buckets wider than one warp."""

        q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
        self._record_bitmap_thresholds(
            2,
            sLowHistogram,
            sWarpSums,
            sState,
            tidx,
            self.low_num_bins,
            True,
        )
        self._partition_bitmap_step(
            2,
            mTopkScore,
            sCandidateBitmap,
            sSelectedBitmap,
            sLowHistogram,
            sState,
            q_global,
            eligible_end,
            q_in_pair,
            tidx,
        )
        self._record_bitmap_thresholds(
            3,
            sLowHistogram,
            sWarpSums,
            sState,
            tidx,
            cute.arch.WARP_SIZE,
            False,
        )
        self._finalize_last_radix_step(
            3,
            mTopkScore,
            sCandidateBitmap,
            sSelectedBitmap,
            sWarpSums,
            sOutput,
            sState,
            q_global,
            eligible_end,
            tidx,
        )

    @cute.jit
    def _store_output(
        self,
        sOutput: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_start: cutlass.Int32,
        q_local_base: cutlass.Int32,
        seq_q: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        warp_in_group = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        if warp_in_group == cutlass.Int32(0):
            q_local = q_local_base + q_in_pair
            if q_local < seq_q:
                q_global = q_start + q_local
                sOutputRow = sOutput[(q_in_pair, None)]
                rOutput = cute.make_rmem_tensor((4,), cutlass.Int32)
                slot_base = lane_idx * cutlass.Int32(4)
                for item in cutlass.range_constexpr(4):
                    rOutput[item] = sOutputRow[slot_base + item]
                output_offset = cutlass.Int64(q_global) * cutlass.Int64(
                    self.topk
                ) + cutlass.Int64(slot_base)
                cute.arch.store(
                    (mTopkIdx.iterator + output_offset).llvm_ptr,
                    rOutput.load().ir_value(),
                )
                if lane_idx == cutlass.Int32(0):
                    mTopkLength[q_global] = cutlass.Int32(self.topk)

    @cute.jit
    def _launch_one_row(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        one_row_threads: cutlass.Constexpr[int],
        stream: cuda.CUstream = None,
        solo_row: cutlass.Constexpr[bool] = False,
        min_row_blocks: cutlass.Constexpr[int] = 0,
    ):
        one_row = self._one_row_variant(one_row_threads, solo_row, min_row_blocks)
        one_row.kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            max_seqlen_q,
        ).launch(
            grid=(max_seqlen_q, batch, 1),
            block=(one_row_threads, 1, 1),
            stream=stream,
            min_blocks_per_mp=one_row.min_blocks_per_mp,
            use_pdl=self.use_pdl,
        )

    def _one_row_variant(
        self, one_row_threads: int, solo_row: bool = False, min_row_blocks: int = 0
    ) -> "InferenceIndexerTopkSm100":
        """One-row CTA of ``one_row_threads`` threads: this selector's forced
        blocks, tier, staging, device limits and dispatch cutoffs."""
        return InferenceIndexerTopkSm100(
            q_heads=self.q_heads,
            block_size=self.block_size,
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            threads_per_cta=one_row_threads,
            num_bins=self.num_bins,
            causal=self.causal,
            use_pdl=self.use_pdl,
            max_kv_blocks=self.max_kv_blocks,
            stage_row_in_smem=self.stage_row_in_smem,
            wide_one_row_max_rows=self.wide_one_row_max_rows,
            word_prefilter_min_words=self.word_prefilter_min_words,
            _q_per_cta=1,
            _device_limits=self.device_limits,
            _solo_row=solo_row,
            _min_row_blocks=min_row_blocks,
        )

    def _short_row_selector(self) -> Optional["_FewRowSelector"]:
        """Register-resident selector of this one-row CTA's short rows.

        SM103 65536-block solo, doubled and regular one-row CTAs with ranked
        slots select rows whose eligible blocks fit ``threads x slots`` with
        the few-row body on the CTA's own threads; None keeps the plain
        kernel (the hybrid's radix grid, SM100, other tiers, paired CTAs).
        """

        if not (
            self.q_per_cta == 1
            and self.native_sm103
            and self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS
            and self.need > 0
            and self.min_row_blocks == 0
        ):
            return None
        keys = SHORT_ROW_REGULAR_KEYS
        live_keys = SHORT_ROW_REGULAR_LIVE_KEYS
        if self.solo_row:
            keys = SHORT_ROW_SOLO_KEYS
            live_keys = SHORT_ROW_SOLO_LIVE_KEYS
        elif self.threads_per_cta == FEW_ROW_MAX_THREADS:
            # Doubled CTAs (two 1024-thread CTAs per SM at 32 registers per
            # thread): one key slot per thread (rows of up to 1025 visible
            # blocks) and no narrower widths, so the extra body stays small
            # next to their register-bound long-row streaming.
            keys = SHORT_ROW_DOUBLED_KEYS
            live_keys = SHORT_ROW_DOUBLED_LIVE_KEYS
        return _FewRowSelector(
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            block_size=self.block_size,
            max_kv_blocks=self.threads_per_cta * keys,
            use_pdl=self.use_pdl,
            threads=self.threads_per_cta,
            keys_per_thread=keys,
            live_keys=live_keys,
        )

    @cute.jit
    def _short_row_select(
        self,
        mTopkScore: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        sHist: cute.Tensor,
        sBitmap: cute.Tensor,
        sRed: cute.Tensor,
        sScan: cute.Tensor,
        sPub: cute.Tensor,
        sCandKey: cute.Tensor,
        sCandId: cute.Tensor,
        sCandCount: cute.Tensor,
        q_global: cutlass.Int32,
        visible_blocks: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Few-row selection of one short ranked row on this CTA's threads.

        The row's eligible blocks ``[0, V - 1)`` fit the selector's key slots;
        the CTA-uniform count of slots holding an eligible block picks the
        narrowest compiled pass width, as in ``_FewRowSelector.kernel``.
        """

        short_sel = self._short_row_selector()
        # Every level of the short-row body owns a zeroed histogram (the
        # long rows' prologue stays as before: only short rows clear it).
        for i in cutlass.range_constexpr(
            FEW_ROW_LEVELS * FEW_ROW_BINS // self.threads_per_cta
        ):
            sHist[tidx + cutlass.Int32(i * self.threads_per_cta)] = cutlass.Int32(0)
        if tidx == cutlass.Int32(0):
            sCandCount[0] = cutlass.Int32(0)
        cute.arch.sync_threads()
        frontier = visible_blocks - cutlass.Int32(1)
        short_sel._select_live(
            tidx,
            sHist,
            sBitmap,
            sRed,
            sScan,
            sPub,
            sCandKey,
            sCandId,
            sCandCount,
            _global_address(mTopkScore[(q_global, None)].iterator),
            frontier,
            frontier,
            q_global,
            mTopkIdx,
            mTopkLength,
        )

    @cute.jit
    def _long_row_select(
        self,
        mTopkScore: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        sCandidateBitmap: cute.Tensor,
        sSelectedBitmap: cute.Tensor,
        sHighHistogram: cute.Tensor,
        sLowHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        sTieKeys: cute.Tensor,
        sTieIds: cute.Tensor,
        sTaskMeta: cute.Tensor,
        q_local: cutlass.Int32,
        init_end: cutlass.Int32,
        local_begin: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        group_tidx: cutlass.Int32,
        tidx: cutlass.Int32,
    ):
        """Radix selection of one ranked row: L2 hint, radix chain, store."""

        # One bulk L2 hint of the row's eligible prefix ahead of the
        # strided vector pass; prefixes of at most one 16-byte vector
        # per group thread are not hinted.
        score_bytes = cutlass.const_expr(
            2 if mTopkScore.element_type == cutlass.Float16 else 4
        )
        # The hint is issued only while that many rows of this call's
        # score-row stride fit in L2 (the call's own geometry, never
        # the compiled tier or a buffer capacity).
        row_stride_bytes = cutlass.Int64(
            mTopkScore.shape[1]
        ) * cutlass.Int64(score_bytes)
        hint_rows = cutlass.Int64(self.radix_prefetch_rows)
        if cutlass.const_expr(
            self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS
            and self.native_sm103
            and self.q_per_cta == 1
        ):
            # SM103 one-row CTAs (solo, doubled and regular): the
            # row's own eligible prefix, times the rows the launch
            # keeps resident (65536-block rows stream every pass
            # from global memory, so the hinted prefix serves both
            # passes, and the bulk hint keeps the whole row in
            # flight however few loads each thread issues).
            row_stride_bytes = cutlass.Int64(
                local_begin * cutlass.Int32(score_bytes)
            )
            hint_rows = cutlass.Int64(self.resident_rows)
        if row_stride_bytes * hint_rows <= cutlass.Int64(self.l2_bytes):
            if group_tidx == cutlass.Int32(0):
                prefix_bytes = (
                    local_begin * cutlass.Int32(score_bytes)
                ) & cutlass.Int32(-16)
                if prefix_bytes > cutlass.Int32(self.threads_per_q * 16):
                    row_global = sTaskMeta[1] + q_local
                    _prefetch_l2_bulk(
                        _global_address(
                            mTopkScore[(row_global, None)].iterator
                        ),
                        prefix_bytes,
                    )
        self._select_full_topk(
            mTopkScore,
            sCandidateBitmap,
            sSelectedBitmap,
            sHighHistogram,
            sLowHistogram,
            sWarpSums,
            sOutput,
            sState,
            sTieKeys,
            sTieIds,
            sTaskMeta[1] + q_local,
            init_end,
            local_begin,
            q_in_pair,
            tidx,
        )
        self._store_output(
            sOutput,
            mTopkIdx,
            mTopkLength,
            sTaskMeta[1],
            sTaskMeta[0],
            sTaskMeta[2],
            tidx,
        )

    def _few_row_bulk_variant(self, keys_per_thread: int) -> "_FewRowSelector":
        """128-thread few-row CTA for many-row launches: eight CTAs' worth
        of registers per SM, so a wave keeps several rows resident per SM."""
        return _FewRowSelector(
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            block_size=self.block_size,
            max_kv_blocks=128 * keys_per_thread,
            use_pdl=self.use_pdl,
            threads=128,
            min_blocks_per_mp=FEW_ROW_BULK_CTAS_PER_SM,
            keys_per_thread=keys_per_thread,
        )

    def _few_row_variant(self, threads: int, keys_per_thread: int) -> "_FewRowSelector":
        """Few-row CTA of ``threads`` x ``keys_per_thread`` key slots."""
        return _FewRowSelector(
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            block_size=self.block_size,
            max_kv_blocks=threads * keys_per_thread,
            use_pdl=self.use_pdl,
            threads=threads,
            keys_per_thread=keys_per_thread,
            early_dependents=self.few_row_early_dependents,
        )

    @cute.jit
    def _split_row_launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # The longest rows stage once in shared memory, in per-warp runs
        # folded as they land, and split the bound and filter passes over
        # sixteen warps; every warp resolves and emits a listed row.
        _SplitRowSelector(
            row_warps=16,
            cta_resolve=True,
            chunked_stage=True,
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            block_size=self.block_size,
            max_kv_blocks=self.max_kv_blocks,
            use_pdl=self.use_pdl,
            sm_count=self.sm_count,
            max_smem_per_sm=self.max_smem_per_sm,
            max_smem_per_cta=self.max_smem_per_cta,
            max_ctas_per_sm=self.max_ctas_per_sm,
        ).launch(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            batch,
            max_seqlen_q,
            stream,
        )

    @cute.jit
    def _split_row4_launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # Every row of the launch stays resident in one staged four-warp CTA
        # (several per SM) instead of queueing a later wave of few-row CTAs.
        _SplitRowSelector(
            row_warps=4,
            topk=self.topk,
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            block_size=self.block_size,
            max_kv_blocks=self.max_kv_blocks,
            use_pdl=self.use_pdl,
            sm_count=self.sm_count,
            max_smem_per_sm=self.max_smem_per_sm,
            max_smem_per_cta=self.max_smem_per_cta,
            max_ctas_per_sm=self.max_ctas_per_sm,
        ).launch(
            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
        )

    @cute.jit
    def _few_row_8192_launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # 8192-tier few-row launches below the warp-path cutoff.
        launch_rows = max_seqlen_q * batch
        if launch_rows > cutlass.Int32(self.sm_count):
            # More rows than SMs: 256-thread CTAs of 32 keys per
            # thread with a register cap keep every row's CTA
            # resident in one wave. Rows whose public score
            # stride fits 6144 blocks drop the last eight key
            # slots per thread. These multi-row-per-SM launches run the
            # single-width selector (``_SingleWidthFewRowSelector``), which
            # releases its dependents after the grid wait: the live-width
            # CTA's larger code costs these waves more than its shorter passes
            # save.
            capped_stride = cutlass.Int32(mTopkScore.shape[1])
            if capped_stride <= cutlass.Int32(5632):
                # Strides that fit 5632 blocks hold 22 keys per
                # thread: no per-key pass walks the two slots per
                # thread past every row's end.
                _SingleWidthFewRowSelector(
                    topk=self.topk,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    block_size=self.block_size,
                    max_kv_blocks=5632,
                    use_pdl=self.use_pdl,
                    threads=self.max_kv_blocks // 32,
                    min_blocks_per_mp=3,
                    keys_per_thread=5632 // (self.max_kv_blocks // 32),
                ).launch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
            elif capped_stride <= cutlass.Int32(6144):
                _SingleWidthFewRowSelector(
                    topk=self.topk,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    block_size=self.block_size,
                    max_kv_blocks=6144,
                    use_pdl=self.use_pdl,
                    threads=self.max_kv_blocks // 32,
                    min_blocks_per_mp=3,
                    keys_per_thread=6144 // (self.max_kv_blocks // 32),
                ).launch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
            else:
                _SingleWidthFewRowSelector(
                    topk=self.topk,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    block_size=self.block_size,
                    max_kv_blocks=self.max_kv_blocks,
                    use_pdl=self.use_pdl,
                    threads=self.max_kv_blocks // 32,
                    min_blocks_per_mp=3,
                ).launch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
        else:
            self._few_row_stride_ladder_launch(
                mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
            )

    @cute.jit
    def _few_row_4096_launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # 4096-tier few-row launches on score-row strides above 3584 blocks.
        launch_rows = max_seqlen_q * batch
        if launch_rows > cutlass.Int32(3 * self.sm_count):
            # More rows than the 512-thread CTAs keep resident in
            # one wave: 256-thread CTAs of sixteen keys per thread
            # with a register cap keep four rows resident per SM
            # (the same warps per SM), so the launch takes half
            # the waves, as the 8192 tier's many-row CTAs do.
            _FewRowSelector(
                topk=self.topk,
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                block_size=self.block_size,
                max_kv_blocks=self.max_kv_blocks,
                use_pdl=self.use_pdl,
                threads=self.max_kv_blocks // 16,
                min_blocks_per_mp=4,
                live_keys=(8, 12),
            ).launch(
                mTopkScore,
                mCuSeqlensQ,
                mCuSeqlensK,
                mRowVisibleBlocks,
                mTopkIdx,
                mTopkLength,
                batch,
                max_seqlen_q,
                stream,
            )
        elif launch_rows <= cutlass.Int32(FEW_ROW_EARLY_DEPENDENT_ROWS):
            # Launches of at most eight rows release the dependents with the
            # kernel's first instruction (``release_at_entry``).
            _FewRowSelector(
                topk=self.topk,
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                block_size=self.block_size,
                max_kv_blocks=self.max_kv_blocks,
                use_pdl=self.use_pdl,
                threads=self.max_kv_blocks // 8,
                live_keys=(2, 4, 6),
                release_at_entry=self.few_row_early_dependents,
            ).launch(
                mTopkScore,
                mCuSeqlensQ,
                mCuSeqlensK,
                mRowVisibleBlocks,
                mTopkIdx,
                mTopkLength,
                batch,
                max_seqlen_q,
                stream,
            )
        else:
            _FewRowSelector(
                topk=self.topk,
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                block_size=self.block_size,
                max_kv_blocks=self.max_kv_blocks,
                use_pdl=self.use_pdl,
                threads=self.max_kv_blocks // 8,
                early_dependents=self.few_row_early_dependents,
                live_keys=(2, 4, 6),
            ).launch(
                mTopkScore,
                mCuSeqlensQ,
                mCuSeqlensK,
                mRowVisibleBlocks,
                mTopkIdx,
                mTopkLength,
                batch,
                max_seqlen_q,
                stream,
            )

    @cute.jit
    def _few_row_stride_ladder_launch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # One CTA per row whose key slots per thread cover the public
        # score-row stride, so no per-key pass walks slots past every row's
        # end. 8192 tier: the tier's upper half of strides (the lower half
        # belongs to the tier below) in four steps of 1024 blocks; the last
        # rung spreads the tier's 8192 key slots over 1024 threads (eight
        # each), which halves every per-key pass of the 512-thread
        # sixteen-key CTA. 16384 tier: register-resident rows beat the staged
        # sixteen-warp CTA only while each thread holds at most twenty keys
        # (strides up to 10240 blocks, in two steps of 1024 on 512 threads);
        # longer rows keep the staged CTA.
        row_stride = cutlass.Int32(mTopkScore.shape[1])
        if cutlass.const_expr(self.max_kv_blocks >= 16384):
            if row_stride <= cutlass.Int32(512 * 18):
                self._few_row_variant(512, 18).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
            elif row_stride <= cutlass.Int32(512 * 20):
                self._few_row_variant(512, 20).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
            else:
                self._split_row_launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
        else:
            if row_stride <= cutlass.Int32(512 * 10):
                self._few_row_variant(512, 10).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
            elif row_stride <= cutlass.Int32(512 * 12):
                self._few_row_variant(512, 12).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
            elif row_stride <= cutlass.Int32(512 * 14):
                self._few_row_variant(512, 14).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )
            else:
                self._few_row_variant(1024, 8).launch(
                    mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                    mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                )

    @cute.jit
    def __call__(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        """Select the rows of ``batch`` requests bounded by ``cu_seqlens``."""

        self._select(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            None,
            mTopkIdx,
            mTopkLength,
            batch,
            max_seqlen_q,
            stream,
        )

    @cute.jit
    def select_rows(
        self,
        mTopkScore: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        num_rows: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        """Select ``num_rows`` (>= 1) flat rows; row ``r`` sees
        ``mRowVisibleBlocks[r]`` (>= 1) blocks of score row ``r``."""

        self._select(
            mTopkScore,
            None,
            None,
            mRowVisibleBlocks,
            mTopkIdx,
            mTopkLength,
            cutlass.Int32(1),
            num_rows,
            stream,
        )

    @cute.jit
    def _select(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        """Launch the selector of this launch's rows, score-row stride and tier.

        A row-table launch is one request of ``max_seqlen_q`` flat rows.
        """

        if cutlass.const_expr(self.need == 0):
            # init_blocks + local_blocks == topk: rows rank no block. Only the
            # one-row radix CTA searches max(need, 1) keys; the other
            # selectors' threshold searches need a ranked slot.
            self._launch_one_row(
                mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                mTopkIdx, mTopkLength, batch, max_seqlen_q,
                self.threads_per_cta, stream,
            )
        elif cutlass.const_expr(
            self.few_row_selector
            and mTopkScore.element_type == cutlass.Float32
            and _FewRowSelector.supports(self.max_kv_blocks)
        ):
            # Launches below the warp-path cutoff are latency bound per row:
            # one register-resident CTA per row replaces the radix CTAs.
            launch_rows = max_seqlen_q * batch
            if launch_rows < cutlass.Int32(self.warp_row_cutoff):
                if cutlass.const_expr(self.max_kv_blocks >= 16384):
                    if launch_rows <= cutlass.Int32(self.sm_count):
                        self._few_row_stride_ladder_launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    else:
                        self._split_row_launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                elif cutlass.const_expr(self.max_kv_blocks >= 8192):
                    if cutlass.const_expr(mRowVisibleBlocks is not None):
                        # Row-table launches past one wave of the three
                        # resident 256-thread few-row CTAs per SM: one staged
                        # four-warp CTA per row keeps every row resident.
                        if launch_rows > cutlass.Int32(3 * self.sm_count):
                            self._split_row4_launch(
                                mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                                mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                            )
                        else:
                            self._few_row_8192_launch(
                                mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                                mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                            )
                    else:
                        self._few_row_8192_launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                else:
                    # The 4096 tier holds eight keys per thread (512-thread
                    # CTAs): every per-key pass is short and the row loads
                    # spread over twice the threads of the 16-key default.
                    # Shorter score rows (public row stride) take the variant
                    # with the fewest key slots that still covers the stride,
                    # so no per-key pass walks slots past every row's end.
                    row_stride = cutlass.Int32(mTopkScore.shape[1])
                    if row_stride <= cutlass.Int32(256):
                        self._few_row_variant(256, 1).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(1024):
                        self._few_row_variant(512, 2).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(1536):
                        self._few_row_variant(512, 3).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(2048):
                        self._few_row_variant(512, 4).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(2560):
                        self._few_row_variant(512, 5).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(3072):
                        self._few_row_variant(512, 6).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(3584):
                        self._few_row_variant(512, 7).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    else:
                        if cutlass.const_expr(mRowVisibleBlocks is not None):
                            # Row-table launches past one wave of the four-per-SM
                            # 256-thread CTAs: one staged four-warp CTA per row
                            # keeps every row resident in one wave.
                            if launch_rows > cutlass.Int32(4 * self.sm_count):
                                self._split_row4_launch(
                                    mTopkScore, mCuSeqlensQ, mCuSeqlensK,
                                    mRowVisibleBlocks, mTopkIdx, mTopkLength, batch,
                                    max_seqlen_q, stream,
                                )
                            else:
                                self._few_row_4096_launch(
                                    mTopkScore, mCuSeqlensQ, mCuSeqlensK,
                                    mRowVisibleBlocks, mTopkIdx, mTopkLength, batch,
                                    max_seqlen_q, stream,
                                )
                        else:
                            self._few_row_4096_launch(
                                mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                                mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                            )
            elif cutlass.const_expr(self.max_kv_blocks >= 8192):
                # Up to the bulk cutoff, rows of the two largest few-row tiers
                # select faster as one 4- or 16-warp staged-row CTA per row
                # than as one warp per row. These launches hold several waves
                # of rows: the 4-warp CTA's smaller per-warp partial arrays
                # keep six 8192-tier rows resident per SM instead of five.
                if cutlass.const_expr(
                    self.few_row_bulk_rows and self.max_kv_blocks == 8192
                ):
                    # 8192-tier launches past the bulk cutoff also stage each
                    # row once: the warp-per-row path reads every row twice
                    # and its filter pass misses L2 on these long rows.
                    _SplitRowSelector(
                        row_warps=4,
                        topk=self.topk,
                        init_blocks=self.init_blocks,
                        local_blocks=self.local_blocks,
                        block_size=self.block_size,
                        max_kv_blocks=self.max_kv_blocks,
                        use_pdl=self.use_pdl,
                        sm_count=self.sm_count,
                        max_smem_per_sm=self.max_smem_per_sm,
                        max_smem_per_cta=self.max_smem_per_cta,
                        max_ctas_per_sm=self.max_ctas_per_sm,
                    ).launch(
                        mTopkScore,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mRowVisibleBlocks,
                        mTopkIdx,
                        mTopkLength,
                        batch,
                        max_seqlen_q,
                        stream,
                    )
                else:
                    if launch_rows < cutlass.Int32(self.bulk_row_cutoff):
                        _SplitRowSelector(
                            row_warps=4 if self.max_kv_blocks <= 8192 else 16,
                            topk=self.topk,
                            init_blocks=self.init_blocks,
                            local_blocks=self.local_blocks,
                            block_size=self.block_size,
                            max_kv_blocks=self.max_kv_blocks,
                            use_pdl=self.use_pdl,
                            sm_count=self.sm_count,
                            max_smem_per_sm=self.max_smem_per_sm,
                            max_smem_per_cta=self.max_smem_per_cta,
                            max_ctas_per_sm=self.max_ctas_per_sm,
                        ).launch(
                            mTopkScore,
                            mCuSeqlensQ,
                            mCuSeqlensK,
                            mRowVisibleBlocks,
                            mTopkIdx,
                            mTopkLength,
                            batch,
                            max_seqlen_q,
                            stream,
                        )
                    else:
                        self._dispatch(
                            mTopkScore,
                            mCuSeqlensQ,
                            mCuSeqlensK,
                            mRowVisibleBlocks,
                            mTopkIdx,
                            mTopkLength,
                            batch,
                            max_seqlen_q,
                            stream,
                        )
            elif cutlass.const_expr(self.few_row_bulk_rows):
                # Many short rows: one four-warp CTA per row keeps the row's
                # keys in registers (at most sixteen per thread) and several
                # rows resident per SM, so each row's selection is a short
                # chain of CTA barriers instead of one warp's serial passes.
                row_stride = cutlass.Int32(mTopkScore.shape[1])
                # Rows of 1025-2048 blocks in launches past one and a half
                # few-row waves (and every launch past the bulk cutoff) use the
                # single-warp staged-row CTAs of ``_dispatch``, which are
                # faster there.
                use_dispatch = cutlass.Boolean(False)
                if launch_rows < cutlass.Int32(
                    self.bulk_row_cutoff
                ) and row_stride <= cutlass.Int32(2048):
                    if row_stride <= cutlass.Int32(512):
                        self._few_row_bulk_variant(4).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif row_stride <= cutlass.Int32(1024):
                        self._few_row_bulk_variant(8).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    elif launch_rows > cutlass.Int32(self.few_row_wide_key_max_rows):
                        use_dispatch = cutlass.Boolean(True)
                    elif row_stride <= cutlass.Int32(1536):
                        self._few_row_bulk_variant(12).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                    else:
                        self._few_row_bulk_variant(16).launch(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK, mRowVisibleBlocks,
                            mTopkIdx, mTopkLength, batch, max_seqlen_q, stream,
                        )
                elif launch_rows < cutlass.Int32(self.bulk_row_cutoff):
                    # Longer rows split their two row-length passes over the
                    # four warps of one staged-row CTA, as in the 8192 tier.
                    _SplitRowSelector(
                        row_warps=4,
                        topk=self.topk,
                        init_blocks=self.init_blocks,
                        local_blocks=self.local_blocks,
                        block_size=self.block_size,
                        max_kv_blocks=self.max_kv_blocks,
                        use_pdl=self.use_pdl,
                        sm_count=self.sm_count,
                        max_smem_per_sm=self.max_smem_per_sm,
                        max_smem_per_cta=self.max_smem_per_cta,
                        max_ctas_per_sm=self.max_ctas_per_sm,
                    ).launch(
                        mTopkScore,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mRowVisibleBlocks,
                        mTopkIdx,
                        mTopkLength,
                        batch,
                        max_seqlen_q,
                        stream,
                    )
                else:
                    use_dispatch = cutlass.Boolean(True)
                if use_dispatch:
                    self._dispatch(
                        mTopkScore,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mRowVisibleBlocks,
                        mTopkIdx,
                        mTopkLength,
                        batch,
                        max_seqlen_q,
                        stream,
                    )
            else:
                self._dispatch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
        else:
            self._dispatch(
                mTopkScore,
                mCuSeqlensQ,
                mCuSeqlensK,
                mRowVisibleBlocks,
                mTopkIdx,
                mTopkLength,
                batch,
                max_seqlen_q,
                stream,
            )

    @cute.jit
    def _dispatch(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # Radix-route cutoffs in waves of the queried CTA residency.  One-row
        # CTAs take launches below one wave of regular CTAs (FP16:
        # 2 * max(1, max_kv_blocks // 8192) waves); doubled-thread one-row CTAs
        # take launches below half a wave of doubled CTAs (a full wave at tier
        # 8192).  Larger launches pair two rows per CTA (one in the
        # 65536-block tier).
        regular_ctas_per_sm = cutlass.const_expr(
            max(1, self.max_threads_per_sm // self.threads_per_cta)
        )
        wide_ctas_per_sm = cutlass.const_expr(
            max(1, self.max_threads_per_sm // (self.threads_per_cta * 2))
        )
        one_row_work_waves = cutlass.const_expr(
            2 * max(1, self.max_kv_blocks // 8192)
            if mTopkScore.element_type == cutlass.Float16
            else 1
        )
        q_dispatch_cutoff = cutlass.const_expr(
            self.sm_count * regular_ctas_per_sm * one_row_work_waves
        )
        # 65536-block rows are long enough that the doubled-thread one-row
        # CTAs (two per SM) also win up to a full wave of them on SM103:
        # every row of such a launch is resident at once either way, with
        # twice the threads per row. SM100 keeps its cutoff.
        wide_residency_divisor = cutlass.const_expr(
            1
            if (self.max_kv_blocks == 8192 and self.threads_per_cta == 256)
            or (self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS and self.native_sm103)
            else 2
        )
        wide_dispatch_cutoff = cutlass.const_expr(
            max(
                1,
                self.sm_count * wide_ctas_per_sm // wide_residency_divisor,
            )
        )
        if cutlass.const_expr(mTopkScore.iterator.alignment < 16):
            raise ValueError("TopK requires a 16-byte-aligned topk_score base")
        launch_rows = max_seqlen_q * batch
        if cutlass.const_expr(
            self.native_sm103
            and mTopkScore.element_type == cutlass.Float32
            and self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS
            and mRowVisibleBlocks is not None
        ):
            # SM103, 65536-block FP32 row tables (rows up to 256 KiB stay in
            # global memory): a launch's time is its longest rows' chain of
            # passes. Launches of at most SOLO_ONE_ROW_WAVES waves of one
            # doubled CTA per SM run the solo doubled-thread variant (deeper
            # load batches, own-prefix L2 hint: a long row's passes take a
            # fraction of the regular doubled CTA's, which outweighs the
            # second wave's late start); below ``wide_one_row_max_rows`` rows
            # every row runs on one doubled-thread radix CTA (twice the loads
            # in flight per pass); larger launches keep one regular radix CTA
            # per row, which holds twice the rows resident per SM, instead of
            # the warp-per-row path, whose single warp streams a long row
            # twice from DRAM.
            # Keyed on the arch, the compiled tier, the score dtype, the
            # forward's cutoffs and the launch's row count, not on this step's
            # lengths; SM100 and the other tiers and dtypes keep the dispatch
            # below. Doubled CTAs (two per SM) take at most one wave of rows:
            # past it the regular CTAs keep twice the rows resident, so a
            # launch needs half the waves of short-row or radix chains.
            wide_wave_rows = cutlass.const_expr(self.sm_count * wide_ctas_per_sm)
            if launch_rows <= cutlass.Int32(self.sm_count * self.solo_row_waves):
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta * 2,
                    stream,
                    True,
                )
            elif launch_rows < cutlass.Int32(
                min(self.wide_one_row_max_rows, wide_wave_rows + 1)
            ):
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta * 2,
                    stream,
                )
            elif launch_rows <= cutlass.Int32(
                self.sm_count
                * HYBRID_MIN_WAVES
                * max(1, self.max_threads_per_sm // self.threads_per_cta)
            ):
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta,
                    stream,
                )
            else:
                # Past HYBRID_MIN_WAVES waves of regular one-row CTAs (the
                # row windows of long steps), the radix grid's short rows
                # would each hold a CTA through every barrier of the radix
                # passes: when most sampled rows of the plan's row table are
                # below HYBRID_RADIX_MIN_BLOCKS visible blocks, the
                # warp-per-row grid selects those rows and one-row radix CTAs
                # the longer ones; otherwise the warp-per-row grid exits and
                # the radix CTAs select every row (each row is selected by
                # exactly one of the two grids). Keyed on the launch's row
                # count, the SM count and the plan's row table.
                _WarpRowSelector(
                    topk=self.topk,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    block_size=self.block_size,
                    max_kv_blocks=self.max_kv_blocks,
                    use_pdl=self.use_pdl,
                    max_threads_per_sm=self.max_threads_per_sm,
                    max_smem_per_sm=self.max_smem_per_sm,
                    max_regs_per_sm=self.max_regs_per_sm,
                    sm_count=self.sm_count,
                    l2_bytes=self.l2_bytes,
                    skip_from_blocks=HYBRID_RADIX_MIN_BLOCKS,
                    long_row_batches=self.native_sm103,
                ).launch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta,
                    stream,
                    min_row_blocks=HYBRID_RADIX_MIN_BLOCKS,
                )
        elif launch_rows >= cutlass.Int32(self.warp_row_cutoff):
            # FP32 launches below one warp-path wave stage each row in shared
            # memory (65536-block rows do not fit); FP16 launches keep the warp
            # path, whose packed filter reads half the bytes per score.
            if cutlass.const_expr(
                mTopkScore.element_type == cutlass.Float32
                and self.max_kv_blocks <= SHARED_ROW_MAX_BLOCKS
            ):
                if launch_rows < cutlass.Int32(self.bulk_row_cutoff):
                    if cutlass.const_expr(
                        self.prefer_staged_radix
                        and self.native_sm103
                        and self.max_kv_blocks == SHARED_ROW_MAX_BLOCKS
                    ):
                        # CTA-wide radix resolution keeps all warps involved
                        # when a long staged row has a large threshold bucket.
                        self._launch_one_row(
                            mTopkScore, mCuSeqlensQ, mCuSeqlensK,
                            mRowVisibleBlocks, mTopkIdx, mTopkLength,
                            batch, max_seqlen_q, self.threads_per_cta * 2,
                            stream, True,
                        )
                    else:
                        _BulkRowSelector(
                            topk=self.topk,
                            init_blocks=self.init_blocks,
                            local_blocks=self.local_blocks,
                            block_size=self.block_size,
                            max_kv_blocks=self.max_kv_blocks,
                            use_pdl=self.use_pdl,
                            sm_count=self.sm_count,
                            max_smem_per_sm=self.max_smem_per_sm,
                            max_smem_per_cta=self.max_smem_per_cta,
                            max_ctas_per_sm=self.max_ctas_per_sm,
                        ).launch(
                            mTopkScore,
                            mCuSeqlensQ,
                            mCuSeqlensK,
                            mRowVisibleBlocks,
                            mTopkIdx,
                            mTopkLength,
                            batch,
                            max_seqlen_q,
                            stream,
                        )
                else:
                    _WarpRowSelector(
                        topk=self.topk,
                        init_blocks=self.init_blocks,
                        local_blocks=self.local_blocks,
                        block_size=self.block_size,
                        max_kv_blocks=self.max_kv_blocks,
                        use_pdl=self.use_pdl,
                        max_threads_per_sm=self.max_threads_per_sm,
                        max_smem_per_sm=self.max_smem_per_sm,
                        max_regs_per_sm=self.max_regs_per_sm,
                        sm_count=self.sm_count,
                        l2_bytes=self.l2_bytes,
                        long_row_batches=self.native_sm103,
                    ).launch(
                        mTopkScore,
                        mCuSeqlensQ,
                        mCuSeqlensK,
                        mRowVisibleBlocks,
                        mTopkIdx,
                        mTopkLength,
                        batch,
                        max_seqlen_q,
                        stream,
                    )
            elif cutlass.const_expr(
                mTopkScore.element_type == cutlass.Float32
                and self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS
                and mRowVisibleBlocks is not None
                and self.native_sm103
            ):
                # 65536-block FP32 rows (up to 256 KiB each) do not fit one
                # warp's L2 share across its bound and filter passes: with a
                # warp per row, thousands of long rows are in flight and the
                # filter pass re-reads every row from DRAM. One radix CTA per
                # row keeps a few rows per SM in flight, so its later passes
                # re-read the row from L2. Row-table launches only (one CTA
                # per row, no empty request slots). Keyed on the compiled
                # tier, the launch form, the score dtype and SM103 (SM100
                # keeps the warp-per-row selector), not on this call's
                # lengths.
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta,
                    stream,
                )
            else:
                _WarpRowSelector(
                    topk=self.topk,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    block_size=self.block_size,
                    max_kv_blocks=self.max_kv_blocks,
                    use_pdl=self.use_pdl,
                    max_threads_per_sm=self.max_threads_per_sm,
                    max_smem_per_sm=self.max_smem_per_sm,
                    max_regs_per_sm=self.max_regs_per_sm,
                    sm_count=self.sm_count,
                    l2_bytes=self.l2_bytes,
                    long_row_batches=self.native_sm103,
                ).launch(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )
        elif launch_rows < cutlass.Int32(q_dispatch_cutoff):
            if launch_rows < cutlass.Int32(wide_dispatch_cutoff):
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta * 2,
                    stream,
                )
            else:
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta,
                    stream,
                )
        else:
            if cutlass.const_expr(self.max_kv_blocks > SHARED_ROW_MAX_BLOCKS):
                # Paired 65536-block rows would keep eight bitmap words per thread
                # live in the terminal scan; larger launches keep one row per CTA.
                self._launch_one_row(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    self.threads_per_cta,
                    stream,
                )
            else:
                large_grid = (cute.ceil_div(max_seqlen_q, self.q_per_cta), batch, 1)
                self.kernel(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mRowVisibleBlocks,
                    mTopkIdx,
                    mTopkLength,
                    max_seqlen_q,
                ).launch(
                    grid=large_grid,
                    block=(self.threads_per_cta, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=self.min_blocks_per_mp,
                    use_pdl=self.use_pdl,
                )

    @cute.kernel
    def kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mRowVisibleBlocks: Optional[cute.Tensor],
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        max_seqlen_q: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        task_idx, batch_idx, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        sHighHistogram = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.high_histogram_stride),
                stride=(self.high_histogram_stride, 1),
            ),
            byte_alignment=128,
        )
        sLowHistogram = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.low_row_stride),
                stride=(self.low_row_stride, 1),
            ),
            byte_alignment=128,
        )
        sCandidateBitmap = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.bitmap_words),
                stride=(self.bitmap_words, 1),
            ),
            byte_alignment=128,
        )
        sSelectedBitmap = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.bitmap_words),
                stride=(self.bitmap_words, 1),
            ),
            byte_alignment=128,
        )
        sOutput = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.topk),
                stride=(self.topk, 1),
            ),
            byte_alignment=128,
        )
        sState = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, len(TopkStateSm100)),
                stride=(len(TopkStateSm100), 1),
            ),
            byte_alignment=128,
        )
        sWarpSums = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_warps,)),
            byte_alignment=128,
        )
        sTieKeys = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.tie_capacity),
                stride=(self.tie_capacity, 1),
            ),
            byte_alignment=128,
        )
        sTieIds = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.q_per_cta, self.tie_capacity),
                stride=(self.tie_capacity, 1),
            ),
            byte_alignment=128,
        )
        # q_local_base, q_start, seq_q, then each row's visible blocks, then
        # (``min_row_blocks``) whether this CTA leaves its row to the
        # warp-per-row grid launched before this one.
        sTaskMeta = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (3 + self.q_per_cta + (1 if self.min_row_blocks > 0 else 0),)
            ),
            byte_alignment=16,
        )
        self._word_max = None
        self._word_list = None
        if cutlass.const_expr(
            self.word_prefilter and mTopkScore.element_type == cutlass.Float32
        ):
            # One ordered maximum key per 32-block word of the row.
            self._word_max = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((self.bitmap_words,)),
                byte_alignment=128,
            )
            # The words whose maximum reaches the bound (any order), then
            # their count: every warp of the row takes its share of them.
            self._word_list = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((self.bitmap_words + 4,)),
                byte_alignment=128,
            )
        self._staged_row = None
        if cutlass.const_expr(
            self.stage_row_in_smem
            and self.q_per_cta == 1
            and mTopkScore.element_type == cutlass.Float32
        ):
            self._staged_row = smem.allocate_tensor(
                element_type=mTopkScore.element_type,
                layout=cute.make_layout((self.max_kv_blocks,)),
                byte_alignment=128,
            )
        # Short rows (``_short_row_selector``): the few-row body's zeroed
        # histogram levels, selection bitmap and reduction scratch.
        short_sel = None
        sShortHist = None
        sShortBitmap = None
        sShortRed = None
        sShortScan = None
        sShortPub = None
        sShortCandKey = None
        sShortCandId = None
        sShortCandCount = None
        short_limit = 0
        if cutlass.const_expr(mTopkScore.element_type == cutlass.Float32):
            short_sel = self._short_row_selector()
        if cutlass.const_expr(short_sel is not None):
            short_limit = short_sel.threads * short_sel.keys_per_thread
            # The histogram levels alias the two candidate / selected bitmap
            # planes (allocated back to back above): a row takes the short
            # path or the radix chain, never both, so the planes are free.
            if cutlass.const_expr(
                FEW_ROW_LEVELS * FEW_ROW_BINS > 2 * self.bitmap_words
            ):
                raise ValueError("short-row histograms exceed the bitmap planes")
            sShortHist = cute.make_tensor(
                sCandidateBitmap.iterator,
                cute.make_layout((FEW_ROW_LEVELS * FEW_ROW_BINS,)),
            )
            sShortBitmap = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((short_sel.bitmap_words,)),
                byte_alignment=128,
            )
            sShortRed = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((3 * short_sel.num_warps,)),
                byte_alignment=16,
            )
            sShortScan = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((short_sel.num_warps,)),
                byte_alignment=16,
            )
            sShortPub = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((4,)),
                byte_alignment=16,
            )
            sShortCandKey = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
                byte_alignment=16,
            )
            sShortCandId = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
                byte_alignment=16,
            )
            sShortCandCount = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((4,)),
                byte_alignment=16,
            )

        # One thread resolves the sequence bounds and visible blocks of this
        # CTA's query rows and publishes them through shared memory.
        if tidx == cutlass.Int32(0):
            q_local_base = task_idx * cutlass.Int32(self.q_per_cta)
            q_start, seq_q, seq_k = _request_rows(
                mCuSeqlensQ, mCuSeqlensK, batch_idx, max_seqlen_q
            )
            sTaskMeta[0] = q_local_base
            sTaskMeta[1] = q_start
            sTaskMeta[2] = seq_q
            for row in cutlass.range_constexpr(self.q_per_cta):
                sTaskMeta[3 + row] = _row_visible_blocks(
                    mRowVisibleBlocks,
                    q_start,
                    seq_q,
                    seq_k,
                    q_local_base + cutlass.Int32(row),
                    self.block_size,
                )
        if cutlass.const_expr(self.min_row_blocks > 0):
            if cutlass.const_expr(mRowVisibleBlocks is None or self.q_per_cta != 1):
                raise ValueError("min_row_blocks needs one-row row-table CTAs")
            # Warp 0 takes the warp-per-row grid's decision for this CTA's row:
            # a short row while the sampled row table holds a majority of
            # short rows. Only short-row CTAs sample the table (the branch is
            # warp-uniform: every lane reads the same row entry). Plan-owned
            # table only, ahead of the PDL wait.
            if tidx < cutlass.Int32(cute.arch.WARP_SIZE):
                row_blocks = _row_visible_blocks(
                    mRowVisibleBlocks,
                    cutlass.Int32(0),
                    max_seqlen_q,
                    cutlass.Int32(0),
                    task_idx,
                    self.block_size,
                )
                skip_row = cutlass.Int32(0)
                if row_blocks < cutlass.Int32(self.min_row_blocks):
                    if _short_row_majority(mRowVisibleBlocks, max_seqlen_q, tidx):
                        skip_row = cutlass.Int32(1)
                if tidx == cutlass.Int32(0):
                    sTaskMeta[3 + self.q_per_cta] = skip_row
        # Clear disjoint per-row histograms while thread 0 resolves metadata;
        # this one CTA barrier publishes both the scalar bounds and all zeros.
        self._clear_histograms(sHighHistogram, sLowHistogram, tidx)
        cute.arch.sync_threads()

        q_local_base = sTaskMeta[0]
        seq_q = sTaskMeta[2]
        cta_rows = q_local_base < seq_q
        if cutlass.const_expr(self.min_row_blocks > 0):
            row_skipped = sTaskMeta[3 + self.q_per_cta] != cutlass.Int32(0)
            if cutlass.const_expr(self.use_pdl):
                # CTA 0 waits even when it leaves its row to the warp-per-row
                # grid, so this grid never completes ahead of that grid (whose
                # rows still read the score surface).
                if row_skipped and task_idx + batch_idx == cutlass.Int32(0):
                    cute.arch.griddepcontrol_wait()
            cta_rows = cta_rows and sTaskMeta[3 + self.q_per_cta] == cutlass.Int32(0)
        if cta_rows:
            q_in_pair = tidx // cutlass.Int32(self.threads_per_q)
            group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
            q_local = q_local_base + q_in_pair
            q_valid = q_local < seq_q
            visible_blocks = sTaskMeta[3 + q_in_pair]

            # Each ranked row selects TopK - init_blocks - local_blocks scored
            # blocks from [0, visible_blocks - 1) (its forced blocks hold the
            # sentinel) plus its forced blocks, the frontier block
            # visible_blocks - 1 last. Rows of at most 128 visible blocks take
            # every block instead, so ranked rows fill all 128 slots.
            local_begin = visible_blocks - cutlass.Int32(1)
            init_end = cutlass.Int32(0)

            if group_tidx == cutlass.Int32(0):
                sState[(q_in_pair, int(TopkStateSm100.Found))] = cutlass.Int32(0)
                sState[(q_in_pair, int(TopkStateSm100.TieCount))] = cutlass.Int32(0)
                # The empty key range (all ones, zero) of the first retained
                # set (``_select_full_topk``).
                sState[(q_in_pair, int(TopkStateSm100.BucketMin))] = cutlass.Int32(-1)
                sState[(q_in_pair, int(TopkStateSm100.BucketMax))] = cutlass.Int32(0)
                sState[(q_in_pair, int(TopkStateSm100.TopWords))] = cutlass.Int32(0)

            # The high-digit pass's closing barrier publishes the row leader's
            # state initialization; the PDL wait precedes every read of the
            # score GEMM's scores.
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                # Every consumer of the TopK waits for this grid before reading it,
                # so it may launch and set up now.
                cute.arch.griddepcontrol_launch_dependents()
            # Each query group's row is resolved on its own: a pair's groups
            # synchronize through their own named barriers only.
            if q_valid:
                if visible_blocks > cutlass.Int32(self.topk):
                    if cutlass.const_expr(short_sel is not None):
                        # The row's own eligible blocks pick its path (uniform
                        # across the CTA: one row per CTA). The radix chain
                        # stays the fall-through path, so a long row's
                        # instruction fetch follows the prologue as in the
                        # plain kernel; short rows branch to the few-row body.
                        if local_begin > cutlass.Int32(short_limit):
                            self._long_row_select(
                                mTopkScore,
                                mTopkIdx,
                                mTopkLength,
                                sCandidateBitmap,
                                sSelectedBitmap,
                                sHighHistogram,
                                sLowHistogram,
                                sWarpSums,
                                sOutput,
                                sState,
                                sTieKeys,
                                sTieIds,
                                sTaskMeta,
                                q_local,
                                init_end,
                                local_begin,
                                q_in_pair,
                                group_tidx,
                                tidx,
                            )
                        else:
                            self._short_row_select(
                                mTopkScore,
                                mTopkIdx,
                                mTopkLength,
                                sShortHist,
                                sShortBitmap,
                                sShortRed,
                                sShortScan,
                                sShortPub,
                                sShortCandKey,
                                sShortCandId,
                                sShortCandCount,
                                sTaskMeta[1] + q_local,
                                visible_blocks,
                                tidx,
                            )
                    else:
                        self._long_row_select(
                            mTopkScore,
                            mTopkIdx,
                            mTopkLength,
                            sCandidateBitmap,
                            sSelectedBitmap,
                            sHighHistogram,
                            sLowHistogram,
                            sWarpSums,
                            sOutput,
                            sState,
                            sTieKeys,
                            sTieIds,
                            sTaskMeta,
                            q_local,
                            init_end,
                            local_begin,
                            q_in_pair,
                            group_tidx,
                            tidx,
                        )
                else:
                    # Rows of at most TopK visible blocks take every block.
                    if group_tidx < cutlass.Int32(cute.arch.WARP_SIZE):
                        _store_short_row(
                            mTopkIdx,
                            mTopkLength,
                            sTaskMeta[1] + q_local,
                            visible_blocks,
                            group_tidx,
                            self.topk,
                        )


__all__ = ["InferenceIndexerTopkSm100"]
