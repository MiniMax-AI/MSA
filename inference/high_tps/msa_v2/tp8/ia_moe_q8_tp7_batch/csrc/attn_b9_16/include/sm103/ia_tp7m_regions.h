#pragma once
// Formats of the attention-owned regions of a rank1..7 IA arena slot (offsets and sizes are the
// shared ABI's, ia_m3_abi.h; the formats inside them are the attention kernel's). Host and device.
//   xq image   (NORM -> PROJ units)            main arena kXqTc (the kXqAttnPk region)
//   PROJ parts (PROJ units -> QKFIN)           main arena kQkPart (main heads + K head), tail arena
//                                              kQkPart (tail heads)
//   O image    (item / segment merge -> OPROJ) main arena kORec
//   segments   (item segments -> merger) kPvIn of the head's arena (main heads: main arena, tail
//                                               heads: tail arena), arena::pvin_off slots; written
//                                               at G = 2 only
// Counter lines (ia_m3_abi.h): kCntXqAttnReady and its 3 replica lines (X-ready: NORM -> the PROJ
// gate, the layer MoE's residual_out reads), kCntProjUnit + pass (word = head), kCntOImage (word =
// OPROJ token group), kCntOprojPair (word = group), kCntPvIn (word = token), kCntItemTicket.
#include "ia_m3_abi.h"
#include "ia_unit_layout.h"

namespace m3ia {
namespace tp7m {
namespace region {

namespace ug = unit_geom;

// ---- xq image: the unit B image of the PROJ units (MXFP8 of the NORM output x^, K = the hidden
//   size) ----
// The ABI's kXqTc of the main arena: codes [K block 56][kNCap][128 B] (16-B chunk c of token t at c
// ^ (t & 7)), scales [page 28][kNCap][8 B] at kXqTcSf. Byte offsets of column col of token tok:
__host__ __device__ constexpr size_t xq_code_off(int tok, int col) {
  return arena::kXqTc + ug::img_code_off(tok, col, kNCap);
}
__host__ __device__ constexpr size_t xq_sf_off(int tok, int col) {
  return arena::kXqTcSf + ug::img_sf_off(tok, col, kNCap);
}
static_assert(xq_code_off(9, 0) ==
                      arena::xq_tc_code_off(0, 9) + 16 * size_t(arena::unit_chunk(0, 9)) &&
                  xq_code_off(9, 128 + 16 + 4) ==
                      arena::xq_tc_code_off(1, 9) + 16 * size_t(arena::unit_chunk(1, 9)) + 4 &&
                  xq_sf_off(3, 256 + 32) == arena::xq_tc_sf_off(1, 3) + 1 && ug::kHidden == kH,
              "the xq image is the ABI's kXqTc");

// ---- PROJ unit partial sums, token-major: the ABI's qk_part_unit_off / qk_part_tail_off ----
// FP32 rows, one (K split, half) block of 512 B per 128 rows (the unit's FP32 accumulator). Main
// arena: [token][head 17][K split 4][half 2][row 128] (head 16 = the K head); tail arena:
// [token][tail head 4][K split 14][half 2][row 128]. QKFIN sums the K splits of a (head, half, row)
// in split order (((s0 + s1) + s2) + ...), then rounds once to BF16.
static_assert(ug::kQkMainKSplits == kQkUnitKSplits && ug::kQkTailKSplits == kQkTailKSplitsMax &&
                  arena::kQkPartTok % 16 == 0,
              "the unit K splits of the PROJ tables are the ABI's partial blocks");

// ---- O image: the unit B image of the OPROJ units ----
// K position of (head h, dim d) = 192 h + d: heads 0..15 the main heads, 16..19 the tail heads (16
// + t; the heads past the rank's active ones are written as zero codes with scale byte 127 by every
// call). codes [K block 30][kNCap][128 B] at kORec, scales [page 15][kNCap][8 B] after them.
// Quantization of a (token, head, 32-dim group) from the bf16 output values v: e = mx exponent of
// the group's bf16 amax, codes = E4M3(v x 2^-e) & payload mask, scale byte of e (the
// ia_m3_quant.cuh functions mx_exponent_bf16_value, mx_scale_mul, qmx_payload_mask, mx_scale_byte).
constexpr int kOImgHeads = ug::kMainHeads + ug::kTailMaxHeads; // 20
constexpr size_t kOImgCodes = arena::kORec;
constexpr size_t kOImgScales =
    arena::kORec + size_t(ug::kOImgK / ug::kKBlock) * kNCap * ug::kKBlock;
static_assert(kOImgScales + size_t(ug::kWoPages) * kNCap * ug::kSfPerRow <=
                      arena::kORec + arena::kORecTok * kNCap &&
                  ug::kOImgK == kOImgHeads * ug::kVDim && kOImgCodes == arena::kOImg &&
                  kOImgScales == arena::kOImgSf,
              "the O image (2,027,520 B at kNCap 512) fits the O record region");
__host__ __device__ constexpr size_t oimg_code_off(int tok, int head, int dim) {
  return kOImgCodes + ug::img_code_off(tok, ug::oimg_kpos(head, dim), kNCap);
}
__host__ __device__ constexpr size_t oimg_sf_off(int tok, int head, int dim) {
  return kOImgScales + ug::img_sf_off(tok, ug::oimg_kpos(head, dim), kNCap);
}

// ---- item segment records ----
// At G = 2 segment g's record of (token, head) is the tagged 16-B records of ia_tp7m_item.cuh
// seg_chunk_rec in the kPvIn slots arena::pvin_off(tok, g, head) and pvin_off(tok, g + 2, head) of
// the head's arena (main heads in the main arena, tail heads h - 16 in the tail arena; 48 per
// column: BF16 O, FP32 LSE and a check word; tag = nonfinite_tag of the head arena's slot epoch;
// each chunk's last record published with a release, seg_chunk_store). At G = 1 (G <= 2 for every
// call) no segment record is written.

} // namespace region
} // namespace tp7m
} // namespace m3ia
