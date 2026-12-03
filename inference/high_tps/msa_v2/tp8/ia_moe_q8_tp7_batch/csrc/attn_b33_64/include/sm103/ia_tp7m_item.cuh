#pragma once
// Transposed attention item of the multi-request TP7 attention (token item): columns = the heads
// of one token (16 main + up to 4 tail, kHeadsMax = 20; 32 with zero rows); tiles = consecutive 8
// entries of the token's selection list, in list order.
// Per tile of 128 keys (8 blocks of 16 rows):
//   S^T [key 128][col N] = K . Q^T tcgen05.mma kind::f8f6f4 (E4M3, FP32), M128 x N x K256 (8 K32
//                                      steps); A = the K panel (K-major, 128-B swizzle), B = Q^T
//                                      (K-major, 128-B swizzle)
//   softmax per column: m = max over the valid keys (selection, causal: key position <= past + j),
//                      mc = RN(m c) (0 for a column without a valid key), p = ex2.approx.ftz.f32 of
//                      the FP32 RN(RN(S c) - mc), P = E4M3 of that FP32 p, l = the FP32 sum
//                      of the four softmax warps' FP32 sums of the same FP32 p (xsum20_quarter's
//                      tree over the warp's 32 keys on the softmax warps, its last two levels on
//                      merge warp kCoefQ), live = a valid key in the tile (mcb != -inf: the same
//                      columns as l >= 0.5, since the maximum's exponential is 1)
//   O^T [dim][col] = V^T . P^T dims 64..191 one M128 MMA, dims 0..63 one M64 MMA (Layout F, lanes
//                                      0..15 of each quarter), 4 K32 steps; A = the panel's value
//                                      columns (V = K[64:256], MN-major, 128-B swizzle), B = P^T
//                                      (MN-major, 32-B swizzle)
// Merge, per column, in tile order, with unnormalized FP32 accumulators in the merge warps'
// registers (merge_loop): state (M, W, acc); a dead tile leaves it; a live tile with Mn = max(M,
// mc), a = 2^(M - Mn) (0 while M = -inf, 1 if M = Mn) and c = 2^(mc - Mn) (1 if mc = Mn; tc_exp2):
// acc = fma(c, O^T, RN(acc a)), W = RN(RN(W a) + RN(l c)), M = Mn. The item's result: O =
// bf16(div.rn(acc, W)) (0 if W = 0; merged_value). G = item_segments(N) is 1 at every N of this
// instance (item_g): each item is its token's only segment, so the result depends on the token's
// selection only, never on placement or arrival order.
// The copy's projections, the same at every N of the instance: PROJ K splits of 7 pages (main
// units, 4 splits of 56 K32 steps) and of 2 pages (tail units, 14 splits of 16 K32 steps), the
// FP32 partials summed in FP32 by QKFIN (ia_tp7m_proj.cuh); OPROJ whole-K units of 96 + 6 ta K32
// steps as two chains, pages 0..7 (64 steps) and 8.. (at most 56), joined by one RN add, the
// whole-range kernel's K halves and order (ia_tp7m_oproj.cuh).
// Relation to the whole-range kernel (csrc/attn): this copy keeps its softmax probabilities and
// their column sums, its exponential instruction and the RN(x - M) form of its arguments, its final
// division and the RMS-norm statistics of the layer input and of the Q / K head rows. Inside the
// GPU every partial sum is FP32, and no accumulation chain is longer than the whole-range kernel's.
// The copy differs only where its Differences line says. Those differences are mathematically equal
// forms, so the whole-range kernel is this copy's reference within them, not a bitwise one.
// Differences: the tiles' unnormalized PV sums are merged in the tile-maximum frame, with no
// per-tile reciprocal or logarithm, where the whole-range kernel normalizes each tile
// (RN(O^T rcp.rn(l))) and merges in the log-sum-exp frame; the output projection skips the K32
// steps of inactive tail heads (exact zeros).
// Roles (384 threads): warps 0..3 = WG0 (softmax: lane = key, warp = key quarter); warps 4..7 = WG1
// (merge: lane = dim, warp = dim quarter; the running accumulator lives in the merge warps'
// registers, racc / racc64); warps 8..10 = the producer group (96 threads: planner warp 10 -- item
// claim, plan, Q^T loads -- and tile warps 8, 9 -- panel gathers, K8 injection); warp 11 = the MMA
// issuer (the warp elects one lane, which alone runs the issuer loop -- its waits, MMAs and commits
// -- while the other lanes wait at the warp's __syncwarp). A warp that executes .sync.aligned
// tcgen05 instructions never holds a single-thread loop at the same time (the single-thread loops
// of the MMA issuer and the unit engine's MMA warp contain only tcgen05.mma, tcgen05.commit,
// tcgen05.fence and mbarrier waits; their warps reconverge before any .sync.aligned instruction).
// Pipelines (phases derived from counts, every waiter at most one phase behind):
//   panel_full[s] / panel_empty[s]   producer -> issuer, WG0 (tile info) / issuer commit after the
//                                    tile's PV
//   q_full[q] / q_empty[q]           producer -> issuer / issuer commit after the item's last QK
//   s_full[b] / s_free[b]            issuer commit after QK / WG0 after its S^T loads
//   p_full[b]                        WG0 (P^T, coefficients, item header) -> issuer, WG1
//   o_full[b] / o_free[b] issuer commit after PV / WG1 after its O^T loads and accumulator stores
// In this kernel: panel_empty[s] has two arrivals (the PV commit and softmax warp kSmxW's lane 0;
// none of the issuer warp); no s_free arrival or wait (the S^T reuse follows from the issuer's
// pt_full waits); pt_full[b] P^T -> issuer; p_full[b] the item header, the column sums (rsum) and
// the mc row -> WG1 only; plan_full / plan_go planner <-> tile warps. WG0 writes buffer b of tile j
// only after o_free of tile j - kNB, so P^T and the coefficients are never overwritten under a
// reader.
// Named barriers: 3 = WG0 (128 threads), 4 = WG1 (128), 5 = the tile warps (64), 6 = the planner
// warp (32).
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list;
//              logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    the merge warps' direct epilogue writes the token's O image (all 20 head slots: the
//              heads past the rank's as zero codes with scale byte 127; oimg_quant_store), then one
//              arrival on kCntOImage word tok / kOprojGroupTokens and the token's kCntPvIn arrival
//              (merge warp 4 lane 0, asynchronous release adds); a token with an empty selection
//              gets the image of +0 values and the same arrivals from the planner
//              (merge_segments_empty);
//   ACK        every CTA arrives once on the rank's panel barrier after its last selection read
//              (its failed claim); the last of the kGrid arrivals releases ACK = the slot epoch to
//              rank0 (system scope).
#include "ia_m3_quant.cuh"
#include "ia_tc_common.cuh"
#include "ia_tp7m_oproj_plan.h"
#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace attn {
namespace tp7m {

constexpr int kHeadsMax =
    20; // heads of an attention rank: 16 main + up to the ABI's kTailMaxHeads = 4 tail
constexpr int kTokPerReq = 8;                       // tokens of a request
constexpr int kBlockRows = 16;                      // keys of a block
constexpr int kTileBlocks = 8;                      // blocks of a tile
constexpr int kTileKeys = kTileBlocks * kBlockRows; // 128
constexpr int kSelMax = 128;                        // selection entries of a token
constexpr int kTokTilesMax = kSelMax / kTileBlocks; // 16
constexpr int kKDim = 256;
constexpr int kVDim = 192;
constexpr int kProdThreads = 96;
constexpr int kBarWg0 = 3, kBarWg1 = 4, kBarProd = 5;

// ---- panel: 128 key rows of 256 B in two 128-B column regions [128 rows][128 B], chunk c of row R
//   at c ^ (R & 7) (the
// 128-B swizzle: exactly what a 2-D TMA load of the pool's map 1, box 128 B x 16 rows,
// SWIZZLE_128B, writes)
constexpr uint32_t kRegionBytes = uint32_t(kTileKeys) * 128u; // 16,384
constexpr uint32_t kPanelBytes = 2u * kRegionBytes;           // 32,768
__host__ __device__ constexpr uint32_t panel_off(int R, int c16) {
  return uint32_t(c16 >> 3) * kRegionBytes + uint32_t(R) * 128u +
         uint32_t(((c16 & 7) ^ (R & 7)) << 4);
}
__host__ __device__ constexpr uint32_t pt_off(int key, int chunk) {
  return uint32_t(key) * 32u + uint32_t((chunk ^ ((key >> 2) & 1)) << 4);
}
__host__ __device__ constexpr uint32_t qt_off(int row, int nrow, int c16) {
  return uint32_t(c16 >> 3) * uint32_t(nrow) * 128u + uint32_t(row) * 128u +
         uint32_t(((c16 & 7) ^ (row & 7)) << 4);
}
// Instruction descriptors (kind::f8f6f4): D F32 (bit 4), E4M3 A / B, transpose A (bit 15) / B (bit
// 16), N >> 3 at bit 17, M >> 4 at bit 24.
__host__ __device__ constexpr uint32_t idesc_f8(int m, int n, bool ta, bool tb) {
  return (1u << 4) | (uint32_t(ta) << 15) | (uint32_t(tb) << 16) | (uint32_t(n >> 3) << 17) |
         (uint32_t(m >> 4) << 24);
}
// Shared memory matrix descriptor (64 bit): start address >> 4 (bits 0..13), LBO >> 4 (bits
// 16..29), SBO >> 4 (bits 32..45), the fixed version 0b001 at bits 46..48 and the swizzle mode at
// bits 61..63 (2 = 128 B, 4 = 64 B, 6 = 32 B), formed as two 32-bit words: lo = start address >> 4
// | LBO >> 4 << 16, hi = SBO >> 4 | version 1 (bit 14) | swizzle mode << 29. The start address of a
// K step or region is lo + (offset >> 4): no carry leaves the 14-bit field for shared addresses
// below 2^18. The issuer's operands (issuer_run_one, mma_qk8_w / mma_pv8_w):
//   QK A: the K panel, K-major, 128-B swizzle, LBO 16 B, SBO 1,024 B (8 rows x 128 B); K32 step k
//     at region k >> 2, + 32 B (k & 3).
//   QK B: Q^T [kblk 2][nrow][128 B], K-major, 128-B swizzle (chunk c of row r at c ^ (r & 7)), LBO
//     16 B, SBO 1,024 B; K32 step k at + (k >> 2) nrow 128 + (k & 3) 32.
//   PV A: a 128-B region of the panel, MN-major, 128-B swizzle (one 128-dim atom along M), LBO =
//     kRegionBytes, SBO 1,024 B (8 keys x 128 B), starting `byte` bytes into the region (V =
//     K[64:256]): region 1 from byte 0 = V dims 64..191 (M128, lane = dim - 64); region 0 from byte
//     64 = V dims 0..63 (M64: the swizzle acts on the absolute address bits, as for the K-step
//     offsets of a K-major operand; result row m = dim m in lanes 0..15 of TMEM quarter m / 16);
//     K32 step k (keys 32 k ..) at + 4,096 k.
//   PV B: P^T [col block][key 128][32 B], MN-major, 32-B swizzle (chunk c of key row k at c ^ ((k
//     >> 2) & 1)), LBO 4,096 B (the stride between 32-column blocks), SBO 256 B (8 keys x 32 B);
//     K32 step k at + 1,024 k.
__device__ __forceinline__ uint32_t sdesc_lo(uint32_t addr, uint32_t lbo) {
  return ((addr & 0x3FFFFu) >> 4) | (((lbo >> 4) & 0x3FFFu) << 16);
}
__host__ __device__ constexpr uint32_t sdesc_hi(uint32_t sbo, uint32_t mode) {
  return ((sbo >> 4) & 0x3FFFu) | (1u << 14) | (mode << 29);
}
// One lane of a converged warp (elect.sync: the lowest active lane, the same lane on every call of
// a converged warp).
__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.u32 %0, 1, 0, P;\n\t}"
               : "=r"(pred));
  return pred != 0u;
}

// The layer issuer's MMA groups as single asm blocks: one 64-bit descriptor register per operand,
// stepped in place by 64-bit adds of the lo-word offsets (no carry leaves the 14-bit start field
// for shared addresses below 2^18, sdesc_lo), so that the hi words are formed once per group, not
// once per MMA (eight tcgen05.mma kind::f8f6f4 in K-step order, the first with the accumulate
// predicate 0). QK(j): 8 K32 steps k: A = panel + (k >> 2) region + (k & 3) 32 B, B = Q^T + (k >>
// 2) nkb + (k & 3) 32 B (>> 4 units).
__device__ __forceinline__ void mma_qk8_w(uint32_t d, uint32_t alo, uint32_t ahi, uint32_t blo,
                                          uint32_t bhi, uint32_t idesc, uint32_t a_reg16,
                                          uint32_t b_kb16) {
  asm volatile("{\n\t.reg .b64 da, db;\n\t"
               "mov.b64 da, {%1, %2};\n\tmov.b64 db, {%3, %4};\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 0;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, %6;\n\tadd.s64 db, db, %7;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t"
               "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, 1;\n\t}" ::"r"(d),
               "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(idesc), "l"(uint64_t(a_reg16 - 6u)),
               "l"(uint64_t(b_kb16 - 6u))
               : "memory");
}
// PV(j): 4 K32 steps (+ 4,096 B of A, + 1,024 B of B per step) into d (M128, A from region 1) and 4
// into d64 (M64, A from region 0 byte 64 = A of the M128 group - kRegionBytes + 64 B).
__device__ __forceinline__ void mma_pv8_w(uint32_t d128, uint32_t d64, uint32_t vlo, uint32_t vhi,
                                          uint32_t plo, uint32_t phi, uint32_t id128, uint32_t id64,
                                          uint32_t back16) {
  asm volatile("{\n\t.reg .b64 da, db;\n\t"
               "mov.b64 da, {%2, %3};\n\tmov.b64 db, {%4, %5};\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %6, 0;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %6, 1;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %6, 1;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %6, 1;\n\t"
               "sub.s64 da, da, %8;\n\tsub.s64 db, db, 192;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %7, 0;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %7, 1;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %7, 1;\n\t"
               "add.s64 da, da, 256;\n\tadd.s64 db, db, 64;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %7, 1;\n\t}" ::"r"(d128),
               "r"(d64), "r"(vlo), "r"(vhi), "r"(plo), "r"(phi), "r"(id128), "r"(id64),
               "l"(uint64_t(back16))
               : "memory");
}

// ---- item configuration ----
// kNCol columns, kNB pipeline buffers (S^T, P^T, O^T), kNQ Q^T buffers, kPanelSlots panels packed
// from kPanelBase of the dynamic shared memory. The template arguments spell the one configuration
// of the layer kernel (CfgTLayer).
template <int kNCol_, int kNB_, bool kSharedSO_, int kNQ_, int kPanelSlots_, bool kUnion_,
          bool kLayer_ = false>
struct ItemCfg {
  static_assert(kNCol_ == 32 && kNB_ == 5 && !kSharedSO_ && kNQ_ == 2 && kPanelSlots_ == 5 &&
                    !kUnion_ && kLayer_,
                "the layer kernel's item configuration: 32 columns, five buffers, five panels "
                "packed from kPanelBase");
  static constexpr int kNCol = kNCol_, kNB = kNB_, kNQ = kNQ_, kPanelSlots = kPanelSlots_;
  static constexpr bool kLayer = kLayer_; // tested by the static_asserts of the layer's paths
  static constexpr int kChunks = kNCol / 32;
  // tensor memory columns: S^T, then O^T of the M128 PV (V dims 64..191: panel region 1) and of the
  // M64 PV (V dims 0..63: bytes 64..127 of region 0), kNB buffers each; the running accumulator
  // lives in the merge warps' registers
  static constexpr uint32_t kTmS0 = 0;
  static constexpr uint32_t kTmO1280 = uint32_t(kNB * kNCol);           // M128 O^T, buffer 0
  static constexpr uint32_t kTmO640 = kTmO1280 + uint32_t(kNB * kNCol); // M64 O^T, buffer 0
  static constexpr uint32_t kTmEnd = kTmO640 + uint32_t(kNB * kNCol);
  static_assert(kTmEnd <= kTcTmemCols, "item tensor memory");
  __device__ static __forceinline__ uint32_t tm_s(int b) { return kTmS0 + uint32_t(b * kNCol); }
  __device__ static __forceinline__ uint32_t tm_o128(int b) {
    return kTmO1280 + uint32_t(b * kNCol);
  }
  __device__ static __forceinline__ uint32_t tm_o64(int b) { return kTmO640 + uint32_t(b * kNCol); }
  // op scratch map (offsets from the op scratch base)
  static constexpr uint32_t kQtOff = 0u;
  static constexpr uint32_t kQtBytes = uint32_t(kNCol) * 256u;
  static constexpr uint32_t kPtOff = kQtOff + uint32_t(kNQ) * kQtBytes;
  static constexpr uint32_t kPtBytes = uint32_t(kNCol) * 128u;
  // red: float [2 + 2 kNB][4 warps][32]: the column maxima by tile parity (blocks 0, 1), then the
  // softmax warps' FP32 partial column sums (the rsum rows) by buffer b: block 2 + b for the even
  // columns, block 2 + kNB + b for the odd columns (Smem::red)
  static constexpr uint32_t kRedOff = kPtOff + uint32_t(kNB) * kPtBytes;
  static constexpr uint32_t kHdrOff = kRedOff + uint32_t(2 + 2 * kNB) * 512u; // ItemHdr [kNB]
  // the mc rows of the buffers (mcb, softmax warp kSmxW)
  static constexpr uint32_t kStateOff = kHdrOff + uint32_t(kNB) * 32u;
  static constexpr uint32_t kInfoOff =
      kStateOff + uint32_t(kNCol) * 4u * uint32_t(kNB); // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  static constexpr uint32_t kBarOff = kFlagOff + 64u;                           // mbarriers
  // the softmax warps' e1 rows (Smem::e1row) and reserved bytes; the planner's plan buffers lie at
  // kPlanLOff
  static constexpr uint32_t kPlanOff = kBarOff + 512u;
  static constexpr uint32_t kPlanBytes = uint32_t(kSelMax) * 8u;
  // reserved (a 19-head size, no reader); the offsets below follow it
  static constexpr uint32_t kOStageOff = kPlanOff + kPlanBytes;
  static constexpr uint32_t kOStageBytes = 19u * 64u * 2u;
  // layer: the coefficient rows of WG1, float [4][kCoefWWarp / 4] = a, c by column; W by column
  // (written and read at the item's last tile only). Rows 0 and 1 are used (row j & 1 of tile
  // j, written by merge warp kCoefQ alone and read by every merge warp; rows 2, 3 are reserved).
  // The 16x64b cells take their coefficients from the a / c column pairs in registers; floats
  // [40, 88) of each row (the pair-half area) are reserved, not written or read
  static constexpr int kCoefWCols = 20;
  static constexpr uint32_t kCoefWOff = (kOStageOff + kOStageBytes + 15u) & ~15u;
  // rows of a warp (floats): a and c by column [0, 20) [20, 40), [40, 88) unused, W by column
  // [88, 108)
  static constexpr int kCoefWPairHalf = 12;
  static constexpr int kCoefWPA = 2 * kCoefWCols, kCoefWPC = kCoefWPA + 2 * kCoefWPairHalf,
                       kCoefWWeight = kCoefWPC + 2 * kCoefWPairHalf;
  static constexpr uint32_t kCoefWWarp = uint32_t(kCoefWWeight + kCoefWCols) * 4u; // 432
  static_assert(kCoefWWarp % 16u == 0u && (uint32_t(kCoefWCols) * 4u) % 16u == 0u &&
                    (kCoefWPA * 4) % 16 == 0 && (kCoefWPairHalf * 4) % 16 == 0 &&
                    (kCoefWPC * 4) % 16 == 0 && 2 * kCoefWPairHalf >= kCoefWCols,
                "WG1 reads the coefficient rows a, c of columns 0..19 as 16-B vectors (the "
                "pair-half area stays reserved)");
  static constexpr uint32_t kCoefWBytes = 4u * kCoefWWarp;
  // each softmax warp's row of the columns' mc by tile parity (float [2 parities][4 warps][32]),
  // broadcast inside the warp
  static constexpr uint32_t kMcwOff = (kCoefWOff + kCoefWBytes + 15u) & ~15u;
  static constexpr uint32_t kMcwBytes = 2u * 4u * 32u * 4u; // one row per softmax warp and parity
  // the start of the padded O stash (kEpPadOff below); the offsets below follow it
  static constexpr uint32_t kOImgStOff = (kMcwOff + kMcwBytes + 127u) & ~127u;
  static constexpr uint32_t kOImgStCodes =
      uint32_t(::m3ia::tp7m::region::kOImgHeads) * uint32_t(kVDim); // 3,840
  static constexpr uint32_t kOImgStBytes = kOImgStCodes + 15u * 8u;
  // the padded stash at kEpPadOff covers [kOImgStOff, kOImgStOff + 9,600); the rest of the kOImgSt
  // and kEp areas is unused (their sizes place the offsets below)
  static constexpr uint32_t kEpOff = (kOImgStOff + kOImgStBytes + 15u) & ~15u;
  static constexpr uint32_t kEpBytes =
      uint32_t(::m3ia::tp7m::region::kOImgHeads) * uint32_t(kVDim) * 2u + 16u;
  // the MMA issuer's ring of 16 per-item tile counts (Smem::tile_flags: planner lane 0 writes entry
  // qitem mod 16 before its plan_full arrival, the issuer reads entry qi mod 16 at an item's first
  // tile; 64 B); the per-tile gather flags live in the planner's plan buffers (pl_tf)
  static constexpr uint32_t kTileFlagOff = (kEpOff + kEpBytes + 15u) & ~15u;
  // the direct epilogue's bf16 O stash with each (head slot, 32-dim group) of 64 B padded to 80 B
  // ([20 head slots][6 groups][40 halfs], over the kOImgSt and kEp areas): the oimg_quant_store
  // tasks of a warp (task t at 80 t) then read four conflict-free 16-B chunks (a 64-B stride would
  // make them 16-way bank conflicts)
  static constexpr int kEpGroupHalfs = 40, kEpHeadHalfs = 6 * kEpGroupHalfs;
  static constexpr uint32_t kEpPadOff = kOImgStOff;
  static constexpr uint32_t kEpPadBytes =
      uint32_t(::m3ia::tp7m::region::kOImgHeads) * uint32_t(kEpHeadHalfs) * 2u;
  static_assert(kEpPadOff % 16u == 0u && kEpPadOff + kEpPadBytes <= kTileFlagOff && kVDim == 6 * 32,
                "the padded stash starts 16-B aligned in the reserved kOImgSt area and ends below "
                "the tile flags (V dims 6 x 32)");
  static constexpr uint32_t kTileFlagBytes = 64u; // the issuer's ring of 16 tile counts
  // the planner warp's two plan buffers (buffer item & 1): per buffer the entries' pool slots (int
  // [kSelMax]), their block ids (int [kSelMax]), the tiles' gather flags (int [kTokTilesMax]) and
  // the item header (int [16]: kPlanHdr*)
  static constexpr uint32_t kPlanBufBytes =
      uint32_t(kSelMax) * 8u + uint32_t(kTokTilesMax) * 4u + 64u; // 1,152
  static constexpr uint32_t kPlanLOff = (kTileFlagOff + kTileFlagBytes + 15u) & ~15u;
  static constexpr uint32_t kPlanLBytes = 2u * kPlanBufBytes;
  static constexpr uint32_t kScratchEndL = kPlanLOff + kPlanLBytes;
  // the panels packed from kPanelBase of the dynamic shared memory (op scratch and ring are one
  // contiguous region, 229,376 B: five panels at 65,536), the item scratch below kPanelBase
  static constexpr uint32_t kPanelBase = 65536u;
  static constexpr uint32_t kScratchEnd = kScratchEndL;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes && kScratchEndL <= kPanelBase &&
                    kPanelBase + uint32_t(kPanelSlots) * kPanelBytes <= kDynamicSmemBytes,
                "item op scratch fits the 92 KiB op scratch; the packed panels fit the dynamic "
                "shared memory");
};
using CfgTLayer = ItemCfg<32, 5, false, 2, 5, false,
                          true>; // the layer kernel's token item: five packed panels, five buffers
static_assert(CfgTLayer::kPlanOff % 16u == 0u &&
                  CfgTLayer::kPlanOff + uint32_t(CfgTLayer::kNB) * 512u <= CfgTLayer::kCoefWOff &&
                  CfgTLayer::kRedOff + 1024u == CfgTLayer::kRedOff + 2u * 512u,
              "the e1 rows (512 B per buffer: the rsum rows' strides; floats 0..7 of a warp's row "
              "for the even columns, 8..15 for the odd) lie in the layer's unused kPlanOff / "
              "kOStage areas, 16-B aligned");

// barrier indices (8 B each at kBarOff)
constexpr int kBPanelFull = 0, kBPanelEmpty = 6, kBQFull = 12, kBQEmpty = 14, kBSFull = 16,
              kBSFree = 21, kBPFull = 26, kBOFull = 31, kBOFree = 36, kBPtFull = 41,
              kBPlanFull = 46, kBPlanGo = 48,
              kBCount = 49; // up to six panel slots, up to five buffers; layer: two plan buffers
                            // and the plan pacing word
// kBPlanFull[pb] (layer, count 32): the planner warp's 32 lanes published plan buffer pb (an item's
// plan or the end); kBPlanGo (layer, count 64): every tile thread reached its go tile of the item
// it issues (planner_loop / tile_loop). kBPtFull[b] (layer): P^T of buffer b stored by the four
// WG0 warps (the PV operand; the issuer fences it), ahead of the column sums, the mc row and the
// item header that p_full[b] publishes to WG1 (WG1's coefficient warp kCoefQ forms the merge
// coefficients from them)

// Layer: panel_empty of a slot completes a phase per tile with two arrivals, one per reader role of
// the slot: the tcgen05.commit of the tile's PV (the last reader of the panel; a commit covers
// every earlier MMA of the issuing lane, QK(j) included) and the softmax warps' explicit release of
// their TileInfo reads (softmax warp kSmxW = 0, lane 0, after its pt_full arrival and header
// stores; the tile's WG0 named barrier of the column maxima, which every lane of the four softmax
// warps reaches after its TileInfo loads of the tile's start, orders those loads before it). The
// tile warps wait panel_empty alone before they rewrite the slot. The MMA issuer warp reads no
// field of the slot (issuer_run_one loads the planner's ring entry in the kTileFlag area), so it
// has no read to release and makes no panel_empty arrival.
constexpr uint32_t kPanelEmptyLayerArrivals = 1u + 1u;
struct TileInfo { // 128 B, written before the panel_full arrival (blk by tile warp 8 lanes 0..7,
                  // past .. unit by tile thread 0)
  int past;       // the request's past
  int tok;        // token within the request (0..7)
  int flags;      // bit 0 first tile of the item, bit 1 last tile, bit 2 end of the CTA's work
  int unit;       // token index
  int g;          // segment (not written: no reader at G = 1)
  int qb;         // Q^T buffer (not written: the issuer counts the item's first tiles)
  int req;        // request index (not written: no reader)
  int pad;
  int blk[kTileBlocks];       // logical block ids (-1: padding)
  uint32_t mask[kTileBlocks]; // not written or read by the layer kernel
  int pad2[8];
};
static_assert(sizeof(TileInfo) == 128, "tile info");
struct ItemHdr { // 32 B, WG0 -> WG1 per buffer
  int flags, unit, g, req, tok, pad[3];
};
constexpr int kFirst = 1, kLast = 2, kEnd = 4;
// layer: the Wo pages of the CTA's first OPROJ unit(s) prefetched into L2 at its failed claim
// (kOprojL2PrefetchUnits): at most each unit's first kOprojL2PrefetchPages{Early,Late} of its 15
// pages, the depth by finish rank. A CTA of the early cluster (finish rank < early_cluster(N) when
// kGrid does not divide N: it leaves the items one round before the others) issues its prefetch
// while the other CTAs still run their last items, whose K gathers it competes with for HBM, and
// its first unit (an early group's) is not the call's tail: kOprojL2PrefetchPagesEarly = 6 pages.
// Every other CTA (the last finishers, and every CTA when kGrid divides N) prefetches the first
// kOprojL2PrefetchPagesLate = 12 pages of the unit that runs after the last items, at every N. A
// function of N and the finish rank only (numerics-neutral, an L2 prefetch of this call's weights).
constexpr int kOprojL2PrefetchPagesEarly = 6;
constexpr int kOprojL2PrefetchPagesLate = 12;

// ---- inputs and outputs (ia_tp7m_item_phase.cuh item_args) ----
struct ItemArgs {
  int n_tokens, n_req, heads;
  uint32_t use;    // call count of these counters (targets = arrivals per call x use)
  float c;         // RN(scale log2 e)
  const int *past; // [B]
  const int *btab; // [B][bt_pitch] physical page per 32 blocks
  int bt_pitch;
  const uint8_t *kpool;      // [pages][32 blocks][16 rows][256 B]
  const uint8_t *zero16;     // 16 readable bytes (address operand of zero-filled copies)
  uint32_t *seg_cnt;         // [N]: the kCntPvIn word of each token
  uint32_t *ticket;          // item claims
  uint32_t proj_epi_bar; // layer: the CTA's g_tp7m_projepi mbarrier (0: none), waited by the issuer
                         // before its first MMA
  // ---- the layer's records (see the file header) ----
  const int *req_id;          // [B] block-table row of request slot b (null: b)
  const uint8_t *arena_main;  // main IA arena: selection, Q8 (main heads), K8 records
  const uint8_t *arena_tail;  // tail IA arena: Q8 records of the tail heads
  uint8_t *pv_main;           // main IA arena: segment records of the main heads, the O image
  uint8_t *pv_tail;           // tail IA arena: segment records of the tail heads
  uint32_t *oimg_cnt;         // kCntOImage words of the main arena's counter set B
  uint32_t *panel_barrier;    // the rank's panel barrier word of the slot
  uint32_t *selection_ack;    // rank0's ACK word of this rank (null: none)
  uint32_t epoch, tail_epoch; // the slot epochs of the main / tail arena
  int head_base;              // 16 rank: the rank's first global head
  // K pool tensor map (MegaArgs::k_tmap[1]: boxes of 128 B x 16 rows, 128-B swizzle) when use_tma
  // != 0: the blocks whose 16 rows all precede the request's past are loaded by TMA (complete_tx on
  // the panel's full barrier); every other block (padding, the step's blocks, blocks past the
  // history) keeps the zero-filling cp.async gather
  const void *k_tmap;
  int use_tma;
  // the CTA's place in the order of the call's failed claims (0 = the first CTA out of the items),
  // shared memory
  int *rank_out;
  // layer: the CTA's OPROJ unit list (tp7m_oproj::CtaOrder::packed of its finish rank), shared
  // memory; formed by tile warp 9 at the end of its last item (tile_loop) and read by
  // oproj_first_pages and phase_oproj
  uint32_t *order_out;
  // layer: the OPROJ list table g_tp7m_otab, every finish rank's OPROJ list (CtaOrder::packed,
  // kGrid entries), shared memory, formed under PROJ
  const uint32_t *otab;
  int si_claim; // layer: the CTA's static first claim (tp7m_policy::si_claim of its QKFIN column,
                // g_tp7m_si)
  // layer: the Wo unit table (MegaArgs::wo_unit_pages); at its failed claim the CTA prefetches the
  // Wo pages of its first OPROJ units (placed by that finish rank) into L2 (null: none)
  const uint8_t *wo_pages;
};
// ---- layer, G = 1: the release of a token's O image ----
// The merge warps' item epilogue ends with the token's release: merge warp 4 lane 0, after the WG1
// barrier that follows the WG1 threads' image stores, makes the token's two arrivals (its kCntPvIn
// word and its group's kCntOImage word) as asynchronous release adds (red.async.release.gpu:
// cumulative over those stores, without a gpu-scope membar on the warp), so the arrivals need no
// hand-off to another warp.

// 2-D TMA load of one box (x = byte column, y = pool row) into shared memory, completion as
// transaction bytes on bar.
__device__ __forceinline__ void tma_load_2d(uint32_t dst_s, const void *tmap, int x, int y,
                                            uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst_s),
               "l"(reinterpret_cast<uint64_t>(tmap)), "r"(x), "r"(y), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void tma_prefetch_desc(const void *tmap) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(tmap)) : "memory");
}
// A block of the tile is loaded by TMA when the tensor map is valid and every row of it precedes
// the past (no zero fill, no K8 row of the step).
__device__ __forceinline__ bool tma_block(int use_tma, int blk, int past) {
  return use_tma != 0 && blk >= 0 && blk * kBlockRows + kBlockRows <= past;
}
// The layer softmax's column sums in FP32 (an irregular butterfly over the warp's 32 lanes, split
// between the softmax warps and merge warp kCoefQ): the columns 0..kHeadsMax - 1 as kPairs = 10
// FP32 pairs p (fx2: the softmax's ex2.approx.ftz.f32 results, the p whose E4M3 codes form P^T;
// column 2 k low, 2 k + 1 high). Pair k is summed in the lane-bit order 4, 3, 2, 1, 0 (at each
// level the lane's partial over its lane set plus the partner's over the complementary one), every
// add an add.rn.f32x2 (fx2_add: per column the scalar __fadd_rn of two FP32 values), so every
// partial is an FP32 value. This is the addition tree of every pair that a regular 16-pair
// transposed butterfly uses, which exchanges 8 + 4 + 2 + 1 + 1 = 16 pairs (half of its 16 slots
// padding or duplicate pairs), and per column the tree of the whole-range kernel's transposed
// reduction (attn/ ia_tp7m_item.cuh xreduce32: lane bits 16, 8, 4, 2, 1). The irregular butterfly
// splits the ten pairs unevenly: bit 4 pairs 0..4 / 5..9 (5 pairs: 10 shuffles), bit 3 relative
// pairs 0..2 / 3..4 (3 pairs: 6 shuffles), bit 2 { 0, 1 } / { 2 } and { 3 } / { 4 } (2 pairs: 4
// shuffles). This function runs those three levels: lane L returns e0, its pair w2(L) summed over
// the 8 lanes with L's bits 1, 0 (w2(L) = 5 b4 + (b3 ? 3 + b2 : (b2 ? 2 : 0)), b_i = bit i of L),
// and e1, for the lanes with bits 3, 2 clear the second pair 5 b4 + 1 of those 8 lanes. The
// softmax stores e0's two columns into slot L of the warp's two rsum rows (even column, odd
// column) and e1's (lanes 0..3, 16..19) into its e1 row; merge warp kCoefQ performs the bit 1 and
// bit 0 levels (merge_loop: the four FP32 partials p0..p3 of the column at the lanes 4 m ..
// 4 m + 3, one 16-B load, t = RN(RN(p0 + p2) + RN(p1 + p3)); FP32 addition is commutative, so
// either lane's operand order gives the same bits), off the softmax iteration's tail. A softmax
// warp's column sum is the FP32 tree sum of the FP32 p of its 32 keys.
struct E01 {
  uint64_t e0, e1; // FP32 pairs (fx2): the even column low, the odd column high
};
__device__ __forceinline__ E01 xsum20_quarter(const uint64_t (&p)[(kHeadsMax + 1) / 2], int lane) {
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
  uint64_t g[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const uint64_t send = b4 ? p[i] : p[5 + i], keep = b4 ? p[5 + i] : p[i];
    g[i] = fx2_add(keep, __shfl_xor_sync(0xffffffffu, send, 16));
  }
  const uint64_t f0 = fx2_add(b3 ? g[3] : g[0], __shfl_xor_sync(0xffffffffu, b3 ? g[0] : g[3], 8));
  const uint64_t f1 = fx2_add(b3 ? g[4] : g[1], __shfl_xor_sync(0xffffffffu, b3 ? g[1] : g[4], 8));
  const uint64_t f2 = fx2_add(g[2], __shfl_xor_sync(0xffffffffu, g[2], 8));
  const uint64_t e0 =
      fx2_add(b3 ? (b2 ? f1 : f0) : (b2 ? f2 : f0),
              __shfl_xor_sync(0xffffffffu, b3 ? (b2 ? f0 : f1) : (b2 ? f0 : f2), 4));
  const uint64_t e1 = fx2_add(f1, __shfl_xor_sync(0xffffffffu, f1, 4));
  return E01{e0, e1};
}
// Where merge warp kCoefQ finds the four FP32 partials of column c for softmax warp w (as float
// offsets in a row): pair k = c / 2 at lanes 16 b4 + 4 i .. + 3 of the rsum row (k % 5 = 0: i = 0;
// 2, 3, 4: i = 1, 2, 3), pair k % 5 = 1 at floats 4 b4 .. 4 b4 + 3 of the e1 row; an even column
// in the rsum row of red block 2 + b and at these floats of the e1 row, an odd column in the rsum
// row of red block 2 + kNB + b and at 8 + these floats (merge_loop's quarter_sum_lane_s)
__host__ __device__ constexpr bool quarter_sum_in_e1(int c) { return (c >> 1) % 5 == 1; }
__host__ __device__ constexpr int quarter_sum_off(int c) {
  return quarter_sum_in_e1(c)
             ? 4 * ((c >> 1) / 5)
             : 16 * ((c >> 1) / 5) + ((c >> 1) % 5 == 0 ? 0 : 4 * ((c >> 1) % 5 - 1));
}
static_assert(
    quarter_sum_off(0) == 0 && quarter_sum_off(2) == 0 && quarter_sum_off(4) == 4 &&
        quarter_sum_off(6) == 8 && quarter_sum_off(8) == 12 && quarter_sum_off(10) == 16 &&
        quarter_sum_off(12) == 4 && quarter_sum_off(14) == 20 && quarter_sum_off(19) == 28 &&
        quarter_sum_in_e1(3) && quarter_sum_in_e1(13) && !quarter_sum_in_e1(4),
    "the partials of columns 0..19 at lanes 0, 4, 8, 12 (+ 16) of the rsum row or the e1 row");
// ---- shared memory views ----
template <class C> struct Smem {
  uint8_t *base; // op scratch
  uint8_t *ring; // ring base (the panels lie at kPanelBase of the op scratch base)
  // base / ring as shared addresses, converted once in make (opaque copies, kept in
  // registers): the loops' barrier, descriptor and volatile-load addresses are these plus offsets,
  // no generic-to-shared conversion per use
  uint32_t base_s, ring_s;
  __device__ static Smem make(uint8_t *b, uint8_t *r) {
    uint32_t bs = smem_u32(b), rs = r != nullptr ? smem_u32(r) : 0u;
    asm volatile("mov.b32 %0, %0;" : "+r"(bs));
    asm volatile("mov.b32 %0, %0;" : "+r"(rs));
    // the generic views rebuilt from the kept shared addresses (cvta.shared round trip folded by
    // the compiler)
    uint8_t *bg = static_cast<uint8_t *>(__cvta_shared_to_generic(bs));
    uint8_t *rg = r != nullptr ? static_cast<uint8_t *>(__cvta_shared_to_generic(rs)) : nullptr;
    return Smem{bg, rg, bs, rs};
  }
  __device__ uint32_t panel_s(int slot) const {
    return base_s + C::kPanelBase + uint32_t(slot) * kPanelBytes;
  }
  __device__ uint32_t qt_s(int q) const { return base_s + C::kQtOff + uint32_t(q) * C::kQtBytes; }
  __device__ uint32_t pt_s(int b) const { return base_s + C::kPtOff + uint32_t(b) * C::kPtBytes; }
  // TileInfo slot / mc of buffer b (the softmax's and the merge's volatile loads)
  __device__ uint32_t info_s(int slot) const {
    return base_s + C::kInfoOff + uint32_t(slot) * uint32_t(sizeof(TileInfo));
  }
  __device__ uint32_t mcb_s(int b) const {
    return base_s + C::kStateOff + uint32_t(b * C::kNCol) * 4u;
  }
  // red block (float [4 warps][32]): kind 0, the column maxima of tile parity buf; kind 1, the
  // rsum rows of buffer buf, the even columns' (odd = 0: block 2 + buf) or the odd columns' (odd =
  // 1: block 2 + kNB + buf)
  __device__ float *red(int kind, int buf, int odd = 0) const {
    return reinterpret_cast<float *>(base + C::kRedOff) + (kind * 2 + odd * C::kNB + buf) * 128;
  }
  __device__ ItemHdr *hdr(int b) const {
    return reinterpret_cast<ItemHdr *>(base + C::kHdrOff) + b;
  }
  __device__ TileInfo *info(int slot) const {
    return reinterpret_cast<TileInfo *>(base + C::kInfoOff) + slot;
  }
  __device__ int *flags() const { return reinterpret_cast<int *>(base + C::kFlagOff); }
  __device__ int *tile_flags() const { return reinterpret_cast<int *>(base + C::kTileFlagOff); }
  // layer: plan buffer pb of the planner warp (producer_split)
  __device__ int *pl_es(int pb) const {
    return reinterpret_cast<int *>(base + C::kPlanLOff + uint32_t(pb) * C::kPlanBufBytes);
  }
  __device__ int *pl_eb(int pb) const { return pl_es(pb) + kSelMax; }
  __device__ int *pl_tf(int pb) const { return pl_es(pb) + 2 * kSelMax; }
  __device__ int *pl_hdr(int pb) const { return pl_es(pb) + 2 * kSelMax + kTokTilesMax; }
  __device__ uint32_t bar(int i) const { return base_s + C::kBarOff + 8u * uint32_t(i); }
  // layer: the softmax warps' e1 rows of buffer b (float [4 warps][32], the rsum rows' strides;
  // floats 0..15 of each warp's row written: lanes 0..3 / 16..19 at (lane & 3) + ((lane >> 2) & 4)
  // for the even column and 8 more for the odd column) in the layer's unused kPlanOff area
  __device__ float *e1row(int b) const {
    return reinterpret_cast<float *>(base + C::kPlanOff) + b * 128;
  }
  // layer: mc of the columns per buffer (in the state area; the layer has no M / W rows there)
  __device__ float *mcb(int b) const {
    return reinterpret_cast<float *>(base + C::kStateOff) + b * C::kNCol;
  }
  __device__ float *coefw(int q) const {
    return reinterpret_cast<float *>(base + C::kCoefWOff + uint32_t(q) * C::kCoefWWarp);
  }
  __device__ float *mcw(int w, int par = 0) const {
    return reinterpret_cast<float *>(base + C::kMcwOff) + (4 * par + w) * 32;
  }
  __device__ uint16_t *ep_o() const {
    return reinterpret_cast<uint16_t *>(base + C::kEpPadOff);
  } // the padded stash
};

// The initial count of item barrier word i as item_setup sets it (0: a word item_setup leaves
// uninitialized): panel_full (1: tile thread 0's arrive.expect_tx) / panel_empty
// (kPanelEmptyLayerArrivals) of the kPanelSlots slots, q_full (32, the planner lanes) / q_empty of
// both Q^T buffers, then per S/P/O buffer b < kNB s_full 1, s_free 4, p_full 4, o_full 1, o_free 4
// and pt_full 4; plan_full 32 for each plan buffer, plan_go 64.
template <class C> __device__ __forceinline__ uint32_t item_bar_count(int i) {
  static_assert(kBPanelEmpty == kBPanelFull + 6 && kBQFull == kBPanelEmpty + 6 &&
                    kBQEmpty == kBQFull + 2 && kBSFull == kBQEmpty + 2 && kBSFree == kBSFull + 5 &&
                    kBPFull == kBSFree + 5 && kBOFull == kBPFull + 5 && kBOFree == kBOFull + 5 &&
                    kBPtFull == kBOFree + 5 && kBPlanFull == kBPtFull + 5 &&
                    kBPlanGo == kBPlanFull + 2 && kBCount == kBPlanGo + 1,
                "the item barrier words: panel slots in groups of 6, both Q^T buffers, five words "
                "per S/P/O group, "
                "the plan words");
  if (i < kBPanelEmpty)
    return i - kBPanelFull < C::kPanelSlots ? 1u : 0u;
  if (i < kBQFull)
    return i - kBPanelEmpty < C::kPanelSlots ? kPanelEmptyLayerArrivals : 0u;
  if (i < kBQEmpty) // the planner warp's 32 lanes
    return 32u;
  if (i < kBSFull)
    return 1u;
  if (i < kBPtFull) {
    const int grp = (i - kBSFull) / 5,
              b = (i - kBSFull) % 5; // s_full, s_free, p_full, o_full, o_free
    return b < C::kNB ? ((grp == 0 || grp == 3) ? 1u : 4u) : 0u;
  }
  if (i < kBPlanFull)
    return i - kBPtFull < C::kNB ? 4u : 0u;
  if (i < kBPlanGo)
    return 32u;
  return 64u;
}

// Two-lane FP32 arithmetic (sm_100 f32x2; each lane rounded to nearest even: the scalar operations'
// values).
__device__ __forceinline__ float2 mul_rn2(float2 a, float2 b) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}
__device__ __forceinline__ float2 fma_rn2(float2 a, float2 b, float2 c) {
  float2 d;
  asm("{\n\t.reg .b64 ra, rb, rc, rd;\n\tmov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\tmov.b64 "
      "rc, {%6, %7};\n\t"
      "fma.rn.f32x2 rd, ra, rb, rc;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y));
  return d;
}
// One unnormalized merge update of two accumulator cells: acc = first ? RN(c o) : fma(c, o, RN(acc
// a)) per lane.
__device__ __forceinline__ void umerge_cells2(float &acc0, float &acc1, float o0, float o1,
                                              float2 ka, float2 kc, bool first) {
  const float2 o = make_float2(o0, o1);
  const float2 r = first ? mul_rn2(kc, o) : fma_rn2(kc, o, mul_rn2(make_float2(acc0, acc1), ka));
  acc0 = r.x;
  acc1 = r.y;
}

// The merged value of a column with accumulator acc and weight W: acc / W (div.rn), 0 when W = 0.
__device__ __forceinline__ float merged_value(float acc, float W) {
  return W > 0.f ? __fdiv_rn(acc, W) : 0.f;
}

// Column col of an item is head col of its token: valid for the rank's heads.
template <class C> __device__ __forceinline__ bool col_valid(int col, int heads) {
  return col < heads;
}

// Segment record g of (unit, column) at the kPvIn slot pvin_off(tok, g, h) of the head's arena: the
// FP32 lse at + 384, after the place of a bf16 O [192] at + 0. At G = 1 the only record this
// instance writes is an empty item's lse = -inf (planner_loop); no record carries an O.
constexpr int kLayerMainHeads = 16;
constexpr uint32_t kSegLseOff = uint32_t(kVDim) * 2u;
static_assert(kSegLseOff + 4u <= uint32_t(arena::kAttnRecPerHead) * 16u && arena::kSegSlots >= 8 &&
                  kLayerMainHeads == kMaxHeads,
              "a segment record (bf16 O and its lse) fits a token's PV record set of a head");
template <class C>
__device__ __forceinline__ uint16_t *seg_o_at(const ItemArgs &a, int unit, int g, int col) {
  return reinterpret_cast<uint16_t *>(
      col < kLayerMainHeads ? a.pv_main + arena::pvin_off(unit, g, col)
                            : a.pv_tail + arena::pvin_off(unit, g, col - kLayerMainHeads));
}
template <class C>
__device__ __forceinline__ float *seg_lse_at(const ItemArgs &a, int unit, int g, int col) {
  return reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(seg_o_at<C>(a, unit, g, col)) +
                                   kSegLseOff);
}
// Layer: one warp, 32 dims (dims 32 dd + lane) of (token, head): the O image codes of the group and
// its scale byte from the bf16 values v (the MX exponent of the group's bf16 amax; E4M3 of v 2^-e,
// satfinite; zero when e = -127).
__device__ __forceinline__ void oimg_store_group(uint8_t *arena, int tok, int h, int dd, uint16_t v,
                                                 int lane) {
  // the group's bf16 magnitude maximum (integer max of the 15-bit codes: the butterfly's value) in
  // one redux
  const uint32_t amax = __reduce_max_sync(0xffffffffu, uint32_t(v) & 0x7fffu);
  const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
  const uint32_t code =
      e4m3_from_f32(__fmul_rn(bf16_bits_to_f32(v), mx_scale_mul(e))) & qmx_payload_mask(e) & 0xffu;
  arena[::m3ia::tp7m::region::oimg_code_off(tok, h, 32 * dd + lane)] = uint8_t(code);
  if (lane == 0)
    arena[::m3ia::tp7m::region::oimg_sf_off(tok, h, 32 * dd)] = uint8_t(mx_scale_byte(e));
}
// The token's O-image bases (the staged O-image stores): code byte of (head h, dim d) at code +
// (kpos >> 7) kNCap 128 + ((((kpos & 127) >> 4) ^ (tok & 7)) << 4) + (kpos & 15), kpos = 192 h + d,
// and the scale byte of its K32 group at sf + (kpos >> 8) kNCap 8 + ((kpos & 255) >> 5)
// (ia_unit_layout.h img_code_off / img_sf_off of the O image: the same bytes as oimg_store_group;
// static_assert below). ep_idx: the padded stash's position of (head slot col, dim d): 32-dim
// group d >> 5 of col at 40 halfs per group
__device__ __forceinline__ int ep_idx(int col, int d) {
  return col * 240 + (d >> 5) * 40 + (d & 31);
}
struct OImgTok {
  uint8_t *code; // arena + kOImg + tok 128
  uint8_t *sf;   // arena + kOImgSf + tok 8
  uint32_t t7;   // tok & 7
};
__device__ __forceinline__ OImgTok oimg_tok(uint8_t *arena, int tok) {
  return OImgTok{arena + ::m3ia::tp7m::region::kOImgCodes + size_t(tok) * 128u,
                 arena + ::m3ia::tp7m::region::kOImgScales + size_t(tok) * 8u, uint32_t(tok) & 7u};
}
static_assert(::m3ia::tp7m::region::kOImgHeads * kVDim == 32 * 6 * ::m3ia::tp7m::region::kOImgHeads,
              "the O image task t covers kpos 32 t .. 32 t + 31 (six 32-dim groups per head slot)");
// One (head slot, 32-dim group) of the token's O image per thread (task t < 120 = slot t / 6, group
// t % 6, kpos0 = 32 t) from the item's bf16 O in the padded stash eo ([20 head slots][6 groups][40
// halfs], task t's 32 values at 40 t; -0 stored as +0), stored straight to the token's image:
// the bf16 amax as the integer maximum of the 15-bit magnitudes, the MX exponent, E4M3 of v 2^-e
// satfinite per element, zero codes when e = -127, the scale byte; a slot past the rank's heads
// gets zero codes and scale byte 127. The bytes oimg_store_group writes for the group's 32 lanes:
// the two 16-B code chunks of the task (the chunk positions c0 ^ t7, (c0 + 1) ^ t7 of K block kpos0
// >> 7's 128-B row) and its scale byte (page kpos0 >> 8, byte (kpos0 & 255) >> 5): every byte of
// the token's image written once per item.
template <class C>
__device__ __forceinline__ void oimg_quant_store(const OImgTok &otk, const uint16_t *eo, int t,
                                                 int heads) {
  constexpr int kTasks = 6 * ::m3ia::tp7m::region::kOImgHeads; // 120
  if (t >= kTasks)
    return;
  const int col = t / 6, kpos0 = 32 * t;
  uint32_t w[8];
  uint32_t sbyte;
  if (col_valid<C>(col, heads)) {
    uint32_t v[16]; // bf16 pairs (dim 2 k in the low half)
    const uint4 *src =
        reinterpret_cast<const uint4 *>(eo + 40 * t); // task t's group in the padded stash
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint4 x = src[k];
      v[4 * k] = x.x;
      v[4 * k + 1] = x.y;
      v[4 * k + 2] = x.z;
      v[4 * k + 3] = x.w;
    }
    // the magnitudes' maximum by a balanced tree of depth 4, as max.xorsign.abs.bf16x2 on the
    // pairs themselves (bf16x2_max_abs of the BF16-domain E4M3 coder, ia_m3_quant.cuh: per half
    // the input of larger magnitude, its sign the XOR of the signs) and one mask at the end: for
    // these finite values (acc / W) the larger magnitude's 15 bits are the integer maximum of the
    // 15-bit magnitudes, the same mh as max.u16x2 of the masked pairs; max is exact in any order
    uint32_t mt[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
      mt[k] = v[k];
#pragma unroll
    for (int w = 8; w >= 1; w >>= 1)
#pragma unroll
      for (int k = 0; k < w; ++k)
        mt[k] = bf16x2_max_abs(mt[k], mt[k + w]);
    const uint32_t mh = mt[0] & 0x7fff7fffu;
    const uint32_t m = max(mh & 0xffffu, mh >> 16);
    const int e = mx_exponent_bf16_value(__uint_as_float(m << 16));
    const uint32_t keep = qmx_payload_mask(e);
    // the BF16-domain E4M3 coder (ia_m3_quant.cuh bf16x2_mul / e4m3x2_from_bf16x2, the NORM
    // phase's form): each bf16 pair times 2^-e by mul.rn.bf16x2 (2^-e, e in [-127, 127], is a bf16
    // value, the upper half of mx_scale_mul(e)'s f32 bits; a power-of-two scaling of a bf16 value
    // is exact wherever the FP32 path's product is a normal number, and below that both products
    // round to an E4M3 zero), then cvt.rn.satfinite.e4m3x2.bf16x2: the codes of the FP32 path
    // (oimg_store_group); the same byte positions (low pair = low half)
    const uint32_t sb = __float_as_uint(mx_scale_mul(e)) >> 16, sb2 = sb | (sb << 16);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      // the word's two code pairs converted and packed in one asm (the codes of pair 2 k in the
      // low half, 2 k + 1 in the high half)
      uint32_t ck;
      asm("{\n\t.reg .b16 l, h;\n\tcvt.rn.satfinite.e4m3x2.bf16x2 l, "
          "%1;\n\tcvt.rn.satfinite.e4m3x2.bf16x2 h, %2;\n\t"
          "mov.b32 %0, {l, h};\n\t}"
          : "=r"(ck)
          : "r"(bf16x2_mul(v[2 * k], sb2)), "r"(bf16x2_mul(v[2 * k + 1], sb2)));
      w[k] = ck & keep;
    }
    sbyte = mx_scale_byte(e);
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      w[k] = 0u;
    sbyte = mx_scale_byte(0);
  }
  uint8_t *row = otk.code + size_t(kpos0 >> 7) * size_t(kNCap * 128);
  const uint32_t c0 = uint32_t((kpos0 & 127) >> 4);
  *reinterpret_cast<uint4 *>(row + ((c0 ^ otk.t7) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
  *reinterpret_cast<uint4 *>(row + (((c0 + 1u) ^ otk.t7) << 4)) =
      make_uint4(w[4], w[5], w[6], w[7]);
  otk.sf[size_t(kpos0 >> 8) * size_t(kNCap * 8) + size_t((kpos0 & 255) >> 5)] = uint8_t(sbyte);
}
static_assert(
    ::m3ia::tp7m::region::oimg_code_off(5, 7, 70) ==
            ::m3ia::tp7m::region::kOImgCodes + 5u * 128u +
                ((7 * kVDim + 70) >> 7) * size_t(kNCap * 128) +
                ((((((7 * kVDim + 70) & 127) >> 4)) ^ 5u) << 4) + ((7 * kVDim + 70) & 15) &&
        ::m3ia::tp7m::region::oimg_code_off(13, 19, 191) ==
            ::m3ia::tp7m::region::kOImgCodes + 13u * 128u +
                ((19 * kVDim + 191) >> 7) * size_t(kNCap * 128) +
                ((((((19 * kVDim + 191) & 127) >> 4)) ^ 5u) << 4) + ((19 * kVDim + 191) & 15) &&
        ::m3ia::tp7m::region::oimg_sf_off(3, 9, 64) ==
            ::m3ia::tp7m::region::kOImgScales + 3u * 8u +
                ((9 * kVDim + 64) >> 8) * size_t(kNCap * 8) + (((9 * kVDim + 64) & 255) >> 5) &&
        ::m3ia::tp7m::region::kOImgHeads * kVDim == 30 * 128 &&
        (::m3ia::tp7m::region::kOImgHeads * kVDim) % 256 == 0,
    "the O image addressing of the staged stores is the region's");
// The item segments as the compile-time constant 1: G = item_segments(N) is 1 at every N of this
// instance (ShapeTp7::load traps outside kNMin .. kNMax and item_segments is non-increasing in N;
// static_assert below), so the layer has no merge of segment records.
template <class C> __device__ __forceinline__ int item_g(const ItemArgs &) {
  static_assert(::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMin) == 1,
                "layer: G = 1 at every N of the instance");
  return 1;
}
// The O image of a token whose selection is empty (count 0; its item is the token's only segment
// at G = 1): merged_value(0, 0) = +0 in every dim of the rank's heads (oimg_store_group), zero
// codes and scale byte 127 in the other head slots, then the group's barrier and the token's
// O-image arrival, without record loads or merge arithmetic, which keeps the planner loop's code
// small (it lies ahead of the issuer's code in the binary; a code-layout property of CUDA 13.4, to
// be re-checked after a rename or a compiler upgrade). The layer's planner calls it after the
// token's empty segment record and its kCntPvIn arrival (static_assert at the call).
template <class C>
__device__ __forceinline__ void merge_segments_empty(const ItemArgs &a, int unit, int gw,
                                                     int nwarps, int lane, int bar,
                                                     int bar_threads) {
  static_assert(C::kLayer, "the layer's O image");
  const uint16_t v = f32_to_bf16_bits(merged_value(0.f, 0.f)); // the merged value of no key: +0
  for (int col = gw; col < C::kNCol; col += nwarps) {
    if (!col_valid<C>(col, a.heads)) {
      if (col < ::m3ia::tp7m::region::kOImgHeads) { // a head slot the rank does not have: zero
                                                    // codes, scale byte 127
#pragma unroll 1
        for (int dd = 0; dd < 6; ++dd) {
          a.pv_main[::m3ia::tp7m::region::oimg_code_off(unit, col, 32 * dd + lane)] = 0u;
          if (lane == 0)
            a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, col, 32 * dd)] =
                uint8_t(mx_scale_byte(0));
        }
      }
      continue;
    }
#pragma unroll 1
    for (int dd = 0; dd < 6; ++dd)
      oimg_store_group(a.pv_main, unit, col, dd, v, lane);
  }
  // every thread of the group stored its part of the token's image
  named_sync(bar, bar_threads);
  if (gw == 0 && lane == 0)
    red_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
}
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}

// Layer: the step's K8 rows from their records (tag = the slot epoch) in two steps, by tile_loop's
// 64 tile threads: early_load, at the item's first tile, issues every record load of the thread's
// (row, chunk) tasks -- at most two tasks of two records each, rows past .. past + 7 of the item's
// request, whichever tile holds them -- so that their latency passes under the item's earlier
// tiles; tile_store, at each tile holding step rows (after the tile threads' barrier that follows
// the zero rows), re-polls each record until its tag is the slot epoch (a record loaded before
// QKFIN published it) and stores its 8 bytes into the panel.
struct K8Pre {
  static constexpr int kMax =
      4; // (row, chunk) tasks idx = pt, pt + kThreads < 128: at most two, two records each
  const uint8_t *rec[kMax];
  uint64_t lo[kMax], hi[kMax];
  // kThreads: the threads sharing the tasks (pt < kThreads; 2 kThreads >= the 128 tasks)
  template <int kThreads>
  __device__ __forceinline__ void early_load(const ItemArgs &a, int req, int pt) {
    static_assert(2 * kThreads >= kTokPerReq * 16, "at most two (row, chunk) tasks per thread");
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = pt + it * kThreads;
      if (idx < kTokPerReq * 16) {
        const int r8 = idx >> 4, c16 = idx & 15, tok = req * kTokPerReq + r8;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int m = 2 * it + hh;
          rec[m] = a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh);
          ld_rec_gpu(rec[m], lo[m], hi[m]);
        }
      }
    }
  }
  template <class C, int kThreads>
  __device__ __forceinline__ void tile_store(const ItemArgs &a, const Smem<C> &sm, int slot,
                                             int past, int pt) {
    const TileInfo &ti = *sm.info(slot);
    const uint32_t panel = sm.panel_s(slot);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = pt + it * kThreads;
      if (idx < kTokPerReq * 16) {
        const int r8 = idx >> 4, c16 = idx & 15, pos = past + r8, blk = pos >> 4;
        int e = -1;
#pragma unroll
        for (int q = 0; q < kTileBlocks; ++q)
          if (ti.blk[q] == blk)
            e = q;
        if (e >= 0) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int m = 2 * it + hh;
            while (uint32_t(hi[m] >> 32) != a.epoch)
              ld_rec_gpu(rec[m], lo[m], hi[m]);
            sts_64(panel + panel_off(e * kBlockRows + (pos & 15), c16) + 8u * uint32_t(hh),
                   make_uint2(uint32_t(lo[m]), uint32_t(lo[m] >> 32)));
          }
        }
      }
    }
  }
};

// =====================================================================================================================
// Layer producer (producer_split): planner warp 10 and tile warps 8, 9
// =====================================================================================================================
// The layer kernel's producer group splits the producer's two jobs (the item's preparation and its
// tile gathers) over its warps, so that an item's preparation runs while the previous item's tiles
// are still being issued, not between them (a per-item preparation between the tiles would lengthen
// the CTA's item chain once per later item):
//   - the planner (warp 10, lanes 0..31) claims the CTA's items, polls the token's selection
//     records, decodes its block list and the block-table words into plan buffer pb = item & 1 (the
//     entries' pool slots and block ids, the tiles' gather flags, the item header), publishes it
//     (kBPlanFull + pb, count 32: every lane after its own stores), then loads the item's Q^T (the
//     rank's heads' Q8 records polled for their tags, heads 0..18 in one loop and a fourth tail
//     head's on its own, kNQ buffers: q_empty waited before a buffer is rewritten; every lane's
//     fence.proxy.async and arrival on q_full, count 32). The claim of item i + 1 waits for
//     kBPlanGo phase i: every tile thread reached tile max(t0, t1 - kPlanAhead) of item i, so the
//     claim stays about kPlanAhead tiles ahead of the end of the CTA's current item and plan
//     buffer (i + 1) & 1 -- last read by the tile threads in item i - 1, which each of them left
//     before its go arrival -- is free. A failed claim publishes the end (header kind 1, the finish
//     rank: the tile warps form the CTA's OPROJ list from it; lane 0 also stores it through
//     ItemArgs::rank_out, the layer's g_tp7m_orank, by which OWNER orders its rounds; OPROJ reads
//     its unit list from g_tp7m_oorder, which tile warp 9 takes from the OPROJ list table
//     g_tp7m_otab), makes the selection ACK arrival (every selection read of the CTA was the
//     planner's, before it) and drains the issuer's q_empty commits of the last kNQ items.
//   - the tile threads (warps 8, 9: pt 0..63) take the plans in order (kBPlanFull + pb, parity
//     (item >> 1) & 1), load the item's step K8 records at its first tile, and issue every tile:
//     the slot's panel_empty wait; a TMA-only tile: the TileInfo, warp 8's __syncwarp and thread
//     0's arrive.expect_tx, then the TMA boxes of its blocks (blocks e = 2 m + tw, both 128-B
//     regions, from the elected lane of tile warp 8 + tw); any other tile: the boxes of its
//     whole-history blocks, the TileInfo, the cp.async history rows and zero rows, the step's K8
//     rows with the tile threads' named barrier kBarTile (64 threads), thread 0's arrive.expect_tx
//     on panel_full. At the end: the Wo L2 prefetch of the CTA's first OPROJ unit
//     (kOprojL2PrefetchPagesEarly = 6 pages on the early cluster, else kOprojL2PrefetchPagesLate =
//     12, by the end header's finish rank), the end marker and the drain of the issuer's
//     panel_empty commits of the last kPanelSlots tiles.
// Barrier phases: kBPlanFull + pb completes once per published plan of that buffer (plan p = 2 n +
// pb is its phase n); the planner publishes plan i + 1 only after kBPlanGo phase i, which the tile
// threads complete only after they took plan i: at most one plan ahead of its readers, so no phase
// of either word runs two ahead of its waiter. The planner waits only for kBPlanGo, q_empty and the
// selection / Q8 records; the tile threads only for kBPlanFull, panel_empty, their own named
// barrier and (a tile holding step rows) the step's K8 records, which QKFIN units publish
// concurrently with ITEM and never waiting on an ITEM role (each CTA's merge warps claim its
// remaining units before merge_loop); kBPlanGo's 64 arrivals per published item (every published
// item has a tile, t0 < t1) are made by every tile thread at a tile it issues; so no wait depends
// on a later arrival of its own waiter.
constexpr int kTileThreads = 64; // warps 8, 9
// the MMA issuer's ring of the planner's items with tiles (their tile counts; 0 = the end), in the
// layer's reserved kTileFlag area; the planner leads the issuer by fewer items than entries (it
// claims an item only after the tile warps reached the go tile of the previous one, and they lead
// the issuer by at most kPanelSlots tiles)
constexpr int kIssuerQ = 16;
// A constant at every N; a later go tile only delays the planner's next claim (its lead over the
// issuer can only shrink)
constexpr int kPlanAhead =
    5; // the go tile: t1 - kPlanAhead of every item (the item's first tile when shorter)
constexpr int kBarTile =
    kBarProd; // the tile threads' named barrier (64 threads; the planner never uses it)
constexpr int kBarPlan =
    6; // the planner warp's named barrier (32 threads; merge_segments_empty of an empty selection)
constexpr int kPlanHdrKind = 0, kPlanHdrUnit = 1, kPlanHdrReq = 3, kPlanHdrTok = 4,
              kPlanHdrPast = 5, kPlanHdrT0 = 6, kPlanHdrT1 = 7, kPlanHdrRank = 9;
static_assert(
    kTileThreads + 32 == kProdThreads && 2 * kTileBlocks <= kTileThreads && kPlanHdrRank < 16 &&
        kPlanAhead >= 1,
    "the producer split: two tile warps and the planner warp; the item header fits its 16 words");

template <class C>
__device__ void planner_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int grid, int lane) {
  const int units = a.n_tokens;
  const int n_items = units * item_g<C>(a);
  const uint32_t inc = uint32_t(max(n_items, grid));
  const uint32_t base = (a.use - 1u) * inc;
  // the CTA's static first item: claim si_claim(qkfin_col(cta, ta), ta) (qkfin_col is a permutation
  // of the CTAs, ia_tp7m_policy.h), ordered by the lateness of the token's QKFIN tasks, formed
  // under PROJ (g_tp7m_si); every static claim 0 .. kGrid - 1 has exactly one CTA
  const int k0 = a.si_claim;
  int k = k0 < n_items ? k0 : -1;
  uint32_t item = 0u, qitem = 0u; // plans published (buffer item & 1), Q^T loads issued
  for (;;) {
    const int pb = int(item & 1u);
    if (item >
        0u) // phase item - 1: every tile thread reached the go tile of the CTA's previous item
      mbar_wait(sm.bar(kBPlanGo), (item - 1u) & 1u);
    if (k < 0) { // claim: every CTA fails exactly once
      uint32_t old = 0u;
      if (lane == 0)
        old = atomicAdd(a.ticket, 1u);
      old = __shfl_sync(0xffffffffu, old, 0);
      k = grid + int(old - base);
    }
    int *hdr = sm.pl_hdr(pb);
    if (k >= n_items) {
      // failed claims take the tickets inc .. inc + grid - 1 of the call in the order the CTAs'
      // planners leave the items
      const int rank = k - int(inc);
      if (lane == 0) {
        hdr[kPlanHdrKind] = 1;
        hdr[kPlanHdrRank] = rank;
        sm.tile_flags()[qitem % uint32_t(kIssuerQ)] =
            0; // the end for the issuer (no further item with tiles)
        if (a.rank_out != nullptr)
          *a.rank_out = rank;
      }
      mbar_arrive(sm.bar(kBPlanFull + pb));
      // Selection ACK: every selection read of this CTA (this warp's, in the plans above) precedes
      // the arrival; the last of the kGrid arrivals of the call releases the records to rank0.
      if (lane == 0) {
        __threadfence();
        const uint32_t before = atomicAdd(a.panel_barrier, 1u);
        if (panel_barrier_last(before, a.epoch) && a.selection_ack != nullptr) {
          fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
          asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(a.selection_ack), "r"(a.epoch)
                       : "memory");
        }
        // drain: the issuer's q_empty commits of the last kNQ Q^T items land before the item
        // barriers are invalidated
        for (uint32_t qq = qitem > uint32_t(C::kNQ) ? qitem - uint32_t(C::kNQ) : 0u; qq < qitem;
             ++qq)
          mbar_wait(sm.bar(kBQEmpty + int(qq % uint32_t(C::kNQ))), (qq / uint32_t(C::kNQ)) & 1u);
      }
      __syncwarp();
      return;
    }
    const int unit0 = k / item_g<C>(a), g = k - unit0 * item_g<C>(a);
    const int unit = unit0; // claims in token order
    const int req = unit / kTokPerReq, tokj = unit % kTokPerReq;
    const int past = a.past[req];
    int *es = sm.pl_es(pb), *eb = sm.pl_eb(pb), *tf = sm.pl_tf(pb);
    // ---- the selection plan on one warp: record r on lane r, then the entries ----
    static_assert(arena::kSelRecPerTok <= 32 && 6 * (arena::kSelRecPerTok - 1) >= kSelMax &&
                      arena::kSelRecSlots == 6 && 4 * 32 == kSelMax,
                  "one selection record per planner lane; four entries per lane");
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    // the CTA's first item (its static claim k0): the records the planner warp read under PROJ when
    // they all carried the epoch then (the stash's flag word); else, and for every later item, the
    // records' own polls
    const bool stashed = item == 0u && k == a.si_claim &&
                         *reinterpret_cast<const volatile uint32_t *>(
                             sm.base + ::m3ia::tp7m::kSelStashFlagOff) == a.epoch;
    if (lane < arena::kSelRecPerTok) {
      const uint8_t *p = a.arena_main + arena::selrec_off(unit, lane);
      uint64_t lo, hi;
      if (stashed) {
        const uint4 v = *reinterpret_cast<const uint4 *>(sm.base + ::m3ia::tp7m::kSelStashOff +
                                                         16u * uint32_t(lane));
        lo = uint64_t(v.x) | (uint64_t(v.y) << 32);
        hi = uint64_t(v.z) | (uint64_t(v.w) << 32);
      } else {
        ld_rec(p, lo, hi);
      }
      while (uint32_t(hi >> 32) != a.epoch) {
        __nanosleep(32);
        ld_rec(p, lo, hi);
      }
      const uint32_t w[3] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi)};
      if (lane == 0) {
        w0 = w[0];
        w1 = w[1];
        w2 = w[2];
      } else {
#pragma unroll
        for (int q = 0; q < arena::kSelRecSlots; ++q) {
          const int e = arena::kSelRecSlots * (lane - 1) + q;
          if (e < kSelMax)
            eb[e] = int((w[q >> 1] >> (16 * (q & 1))) &
                        0xffffu); // the entry's slot (logical block id / 8)
        }
      }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    __syncwarp(); // every lane's entry slots stored
    const int count = min(arena::sel_count(w2), kSelMax);
    const int padded = (count + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
    // the request's block-table row; each lane's four entries decoded first, then their block-table
    // words loaded together
    const int row = a.req_id != nullptr ? a.req_id[req] : req;
    const auto *bt = a.btab + size_t(row) * a.bt_pitch;
    int blk4[4] = {-1, -1, -1, -1};
    // the owners' cumulative counts once per plan (warp-uniform), then entry e's owner as the
    // number of runs that end at or before e: the smallest owner o with e < cum[o] (kWorld - 1 when
    // none), the run search's result
    int cum[kWorld - 1];
    {
      int acc = 0;
#pragma unroll
      for (int o = 0; o < kWorld - 1; ++o) {
        acc += arena::sel_owner_count(w0, w1, o);
        cum[o] = acc;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = lane + 32 * i;
      if (e < count) { // the owner of entry e: the run of the owner counts that holds it
        int owner = 0;
#pragma unroll
        for (int o = 0; o < kWorld - 1; ++o)
          owner += e >= cum[o] ? 1 : 0;
        blk4[i] = arena::sel_block(owner, eb[e]);
      }
    }
    int page4[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (blk4[i] >= 0)
        page4[i] = int(bt[blk4[i] >> 5]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = lane + 32 * i;
      if (e < padded) {
        eb[e] = blk4[i];
        es[e] = blk4[i] >= 0 ? page4[i] * 32 + (blk4[i] & 31) : -1;
      }
    }
    __syncwarp(); // every lane's entries stored
    const int ntile_all = (count + kTileBlocks - 1) / kTileBlocks;
    const int tps = kTokTilesMax / item_g<C>(a);
    const int t0 = min(g * tps, ntile_all), t1 = min((g + 1) * tps, ntile_all);
    if (t0 >= t1) {
      // empty segment (a selection of count 0 at G = 1): an empty record, the arrival, and the
      // token's O image when last (no plan for the tile warps)
      for (int col = lane; col < C::kNCol; col += 32)
        if (col_valid<C>(col, a.heads))
          *seg_lse_at<C>(a, unit, g, col) = -INFINITY;
      __syncwarp();
      uint32_t last = 0u;
      if (lane == 0) {
        __threadfence();
        const uint32_t old = atom_add_acq_rel_gpu(a.seg_cnt + unit, 1u);
        last = old == uint32_t(item_g<C>(a)) * a.use - 1u ? 1u : 0u;
      }
      last = __shfl_sync(0xffffffffu, last, 0);
      // G = item_segments(N) is 1 at every N of this instance (ShapeTp7::load traps outside
      // kNMin .. kNMax, and item_segments is non-increasing in N), so this empty item is the
      // token's only segment record: its O image is merge_segments_empty's
      static_assert(::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMin) == 1,
                    "layer: G = 1 at every N of the instance");
      if (last != 0u)
        merge_segments_empty<C>(a, unit, 0, 1, lane, kBarPlan, 32);
      k = -1;
      continue; // the same plan buffer for the next claim (kBPlanGo phase item - 1 is complete: its
                // wait passes again)
    }
    // the tiles' gather flags: bit e = block e takes the cp.async path (not a whole-history block),
    // bit 8 = a block holds rows of the step (K8 injection); tile ti on lane ti
    static_assert(kTokTilesMax <= 32, "one tile per planner lane");
    if (lane >= t0 && lane < t1) {
      uint32_t f = 0u;
#pragma unroll
      for (int e = 0; e < kTileBlocks; ++e) {
        const int blk = eb[lane * kTileBlocks + e];
        if (blk >= 0 && blk * kBlockRows + kBlockRows > past &&
            blk * kBlockRows <= past + kTokPerReq - 1)
          f |= 0x100u;
        if (!tma_block(a.use_tma, blk, past))
          f |= 1u << e;
      }
      tf[lane] = int(f);
    }
    const int qb = int(qitem % uint32_t(C::kNQ)); // the item's Q^T buffer (its TileInfos carry it)
    if (lane == 0) {
      hdr[kPlanHdrKind] = 0;
      hdr[kPlanHdrUnit] = unit;
      hdr[kPlanHdrReq] = req;
      hdr[kPlanHdrTok] = tokj;
      hdr[kPlanHdrPast] = past;
      hdr[kPlanHdrT0] = t0;
      hdr[kPlanHdrT1] = t1;
      // the item's tile count for the MMA issuer, entry qitem mod kIssuerQ of its ring (the
      // issuer reads it at the item's first tile, after that tile's panel_full wait: plan_full
      // release -> tile warps' acquire -> their panel_full release -> the issuer's acquire)
      sm.tile_flags()[qitem % uint32_t(kIssuerQ)] = t1 - t0;
    }
    mbar_arrive(sm.bar(kBPlanFull + pb)); // every lane, after its plan stores (release.cta)
    ++item;
    // ---- Q^T of the item: one Q8 record (8 dims) per (head, lane), polled for its arena's epoch
    if (qitem >= uint32_t(C::kNQ))
      mbar_wait(sm.bar(kBQEmpty + qb), ((qitem / uint32_t(C::kNQ)) - 1u) & 1u);
    {
      const uint32_t qt = sm.qt_s(qb);
      // every record of the lane (head h, record lane) loaded at once; then each pass stores the
      // records whose tag is the call's and re-loads only the others, all of those loads in flight
      // together (a record published late costs one more round trip, not one per record behind it)
      static_assert(kHeadsMax <= 32, "one pending bit per head");
      const auto rec_of = [&](int h) {
        const bool tl = h >= kLayerMainHeads;
        return (tl ? a.arena_tail : a.arena_main) +
               arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), lane);
      };
      // the loop covers heads 0 .. kQLoop - 1 (19: every rank with up to three tail heads); the
      // twentieth head (a fourth tail head) follows it on its own, on a rank with four tail heads
      // only
      constexpr int kQLoop = kHeadsMax - 1;
      uint64_t qlo[kQLoop], qhi[kQLoop];
      uint32_t pending = 0u;
#pragma unroll
      for (int h = 0; h < kQLoop; ++h) {
        if (h < a.heads) {
          ld_rec_gpu(rec_of(h), qlo[h], qhi[h]);
          pending |= 1u << h;
        }
      }
#pragma unroll 1
      for (;;) {
#pragma unroll
        for (int h = 0; h < kQLoop; ++h) {
          if ((pending >> h) & 1u) {
            const uint32_t tag = h >= kLayerMainHeads ? a.tail_epoch : a.epoch;
            if (uint32_t(qhi[h] >> 32) == tag) {
              sts_64(qt + qt_off(h, C::kNCol, lane >> 1) + 8u * uint32_t(lane & 1),
                     make_uint2(uint32_t(qlo[h]), uint32_t(qlo[h] >> 32)));
              pending &= ~(1u << h);
            }
          }
        }
        if (pending == 0u)
          break;
#pragma unroll
        for (int h = 0; h < kQLoop; ++h)
          if ((pending >> h) & 1u)
            ld_rec_gpu(rec_of(h), qlo[h], qhi[h]);
      }
      static_assert(kQLoop >= kLayerMainHeads,
                    "the twentieth head is a tail head (tail arena, tail epoch)");
      if (a.heads > kQLoop) {
        uint64_t lo, hi;
        ld_rec_gpu(rec_of(kQLoop), lo, hi);
        while (uint32_t(hi >> 32) != a.tail_epoch)
          ld_rec_gpu(rec_of(kQLoop), lo, hi);
        sts_64(qt + qt_off(kQLoop, C::kNCol, lane >> 1) + 8u * uint32_t(lane & 1),
               make_uint2(uint32_t(lo), uint32_t(lo >> 32)));
      }
      fence_proxy_async_smem(); // this lane's Q^T stores before the MMAs that read them (async
                                // proxy)
      mbar_arrive(sm.bar(kBQFull + qb));
      ++qitem;
    }
    k = -1;
  }
}

template <class C>
__device__ void tile_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int pt) {
  static_assert(C::kNB == C::kPanelSlots,
                "tile j's S/P/O buffer and its panel slot are both j mod kPanelSlots");
  // the K-panel boxes carry no L2 cache-policy operand (default priority)
  if (a.use_tma != 0 && pt == 0)
    tma_prefetch_desc(a.k_tmap);
  // the elected lane of each tile warp issues K-pool TMA boxes (async proxy) of whole-history
  // rows; every tile thread runs the fence below, so whichever lane is elected has done its own
  // acquire + fence. The rows: an earlier call -- possibly the immediately preceding launch on this
  // slot -- wrote with generic stores: this thread's own acquire of them is its griddepcontrol.wait
  // at kernel entry (attention_body, every thread), and this fence orders its async-proxy reads
  // after it (the issuing thread itself does the acquire + fence.proxy.async.global)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  uint32_t j = 0u, item = 0u; // tiles issued by this CTA, plans taken
  int rank = -1;
  for (;;) {
    const int pb = int(item & 1u);
    mbar_wait(sm.bar(kBPlanFull + pb), (item >> 1) & 1u);
    const int *hdr = sm.pl_hdr(pb);
    if (hdr[kPlanHdrKind] != 0) {
      rank = hdr[kPlanHdrRank];
      break;
    }
    const int unit = hdr[kPlanHdrUnit], req = hdr[kPlanHdrReq], tokj = hdr[kPlanHdrTok];
    const int past = hdr[kPlanHdrPast], t0 = hdr[kPlanHdrT0], t1 = hdr[kPlanHdrT1];
    const int *es = sm.pl_es(pb), *eb = sm.pl_eb(pb), *tf = sm.pl_tf(pb);
    const int tgo = max(t0, t1 - kPlanAhead);
    // the step's K8 records of the item's request in flight from the item's first tile on
    // (their latency off the tile that holds the step rows); polled again there until published
    K8Pre k8;
    k8.early_load<kTileThreads>(a, req, pt);
#pragma unroll 1
    for (int ti = t0; ti < t1; ++ti) {
      if (ti == tgo) // this thread left the previous item (plan buffer pb ^ 1 read for the last
                     // time): the next claim
        mbar_arrive(sm.bar(kBPlanGo));
      const int slot = int(j % uint32_t(C::kPanelSlots));
      // the tile's gather is a function of the plan alone: the TMA-only and step-row tests and the
      // warp's box rows (ys) are read before the slot wait and the boxes go out right after it; on
      // a tile that is not TMA-only that is ahead of the TileInfo stores and the tile's barrier
      // (which every tile thread still meets before thread 0's arrival)
      const uint32_t f = uint32_t(tf[ti]);
      const bool inject = (f & 0x100u) != 0u;
      const uint32_t cpmask = f & 0xffu;
      int lblk = -1;
      if (pt < kTileBlocks)
        lblk = eb[ti * kTileBlocks + pt];
      // tile warp 8 + tw issues the boxes of blocks e = 2 m + tw (m < 4), both 128-B regions,
      // from one elected lane: the four pool rows are read here (warp-uniform plan words, before
      // the slot wait), so that after the wait the lane issues its boxes back to back from uniform
      // registers (no per-lane operand loop)
      const int tw = pt >> 5;
      int ys[kTileBlocks / 2];
#pragma unroll
      for (int m = 0; m < kTileBlocks / 2; ++m)
        ys[m] = es[ti * kTileBlocks + 2 * m + tw] * kBlockRows;
      // every reader's release of the slot (its panel and TileInfo) for tile j - kPanelSlots:
      // kPanelEmptyLayerArrivals
      if (j >= uint32_t(C::kPanelSlots))
        mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
      const uint32_t panel = sm.panel_s(slot);
      TileInfo *info = sm.info(slot);
      // a TMA-only tile: its TileInfo stores, warp 8's barrier and thread 0's arrive.expect_tx
      // go ahead of the boxes (the phase then completes when the last box lands, not after warp 8's
      // box issue); the other tiles keep the order below (boxes first, then the TileInfo, the
      // generic panel writes and the arrival)
      const bool tma_only = cpmask == 0u && !inject;
      if (tma_only) {
        if (pt < kTileBlocks)
          info->blk[pt] = lblk;
        if (pt == 0) {
          int4 *h4 = reinterpret_cast<int4 *>(info);
          h4[0] = make_int4(past, tokj, (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0), unit);
        }
        if (pt < 32)
          __syncwarp();
        if (pt == 0)
          mbar_arrive_expect_tx(sm.bar(kBPanelFull + slot),
                                uint32_t(kTileBlocks) * uint32_t(kBlockRows * kKDim));
      }
      // the tile's 16 boxes (block e, 128-B region c2) over the two tile warps (blocks e = 2 m + tw
      // from the elected lane of warp 8 + tw, both regions); complete_tx on the slot's
      // panel_full (the phase completes once thread 0's arrive.expect_tx happened and every byte
      // landed)
      if (elect_one()) {
        const uint32_t fb = sm.bar(kBPanelFull + slot);
#pragma unroll
        for (int m = 0; m < kTileBlocks / 2; ++m) {
          if (((cpmask >> (2 * m + tw)) & 1u) == 0u) {
            const uint32_t dst = panel + uint32_t(2 * m + tw) * uint32_t(kBlockRows * 128);
            tma_load_2d(dst, a.k_tmap, 0, ys[m], fb);
            tma_load_2d(dst + kRegionBytes, a.k_tmap, 128, ys[m], fb);
          }
        }
      }
      if (tma_only) {
        ++j;
        continue;
      }
      if (pt < kTileBlocks) // (TileInfo::mask has no reader and is not written)
        info->blk[pt] = lblk;
      if (pt == 0) { // past, tok, flags, unit as one 16-B store
        int4 *h4 = reinterpret_cast<int4 *>(info);
        h4[0] = make_int4(past, tokj, (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0), unit);
      }
      // a tile with a cp.async-path block (cpmask != 0; a block holding step rows is never a
      // whole-history block, so inject implies it): the blocks' rows below their history copied
      // from the pool by cp.async, every other row zeroed by plain shared memory stores (the bytes
      // the zero-filling copies wrote), so that a block without history rows (the step's block at a
      // block-aligned past, padding) needs no asynchronous copy and the tile no cp.async wait; the
      // block ids from the plan buffer (eb, published by plan_full), so no tile-thread barrier
      // precedes these writes. Then (inject) the tile threads' barrier -- every zero row and the
      // TileInfo stores before the K8 rows overwrite the step's rows (records loaded at the item's
      // first tile) --, every thread's proxy fence, the tile threads' barrier, thread 0's
      // arrival.
      bool hist_any = false; // uniform over the tile threads (a function of the plan)
      for (uint32_t m = cpmask; m != 0u; m &= m - 1u) {
        const int e = __ffs(int(m)) - 1;
        const int blk = eb[ti * kTileBlocks + e];
        const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
        hist_any = hist_any || hist > 0;
        const int esl = es[ti * kTileBlocks + e];
        const uint8_t *rows = esl >= 0 ? a.kpool + size_t(esl) * (kBlockRows * kKDim) : a.zero16;
        for (int i = pt; i < kBlockRows * 16; i += kTileThreads) {
          const int r = i >> 4, c16 = i & 15;
          if (r < hist)
            cp_async_16_zfill(panel + panel_off(e * kBlockRows + r, c16),
                              rows + size_t(r) * kKDim + c16 * 16, 16u);
          else
            sts_128(panel + panel_off(e * kBlockRows + r, c16), make_uint4(0u, 0u, 0u, 0u));
        }
      }
      const uint32_t fbar = sm.bar(kBPanelFull + slot);
      {
        if (hist_any) { // this thread's copies of the history rows completed
          cp_async_commit();
          cp_async_wait_0();
        }
        if (inject) {
          named_sync(kBarTile, kTileThreads); // every thread's zero rows / copies and the TileInfo
                                              // stores of the tile
          k8.tile_store<C, kTileThreads>(a, sm, slot, past, pt);
        }
        fence_proxy_async_smem();
        named_sync(kBarTile, kTileThreads);
      }
      if (pt == 0) {
        mbar_arrive_expect_tx(fbar, uint32_t(kTileBlocks - __popc(cpmask)) *
                                        uint32_t(kBlockRows * kKDim));
      }
      ++j;
    }
    ++item;
  }
  // the CTA's OPROJ unit list (tp7m_oproj::cta_order of the finish rank: the placement phase_oproj
  // runs), read by warp 9 from the OPROJ list table g_tp7m_otab formed under PROJ (every lane the
  // same, warp-uniform) and published by its lane 0 (read by oproj_first_pages after the producer
  // barrier that follows this loop, and by phase_oproj after the ITEM phase boundary); then the Wo
  // pages of the CTA's first OPROJ units into L2 while the CTA's last item drains: weights only (no
  // gate, no shared memory, no completion to wait for; one page per lane of warp 9); the units load
  // them after the ITEM phase
  {
    namespace op = ::m3ia::tp7m_oproj;
    namespace ug = ::m3ia::unit_geom;
    if (pt >= 32) {
      // the rank's list from the table formed under PROJ (cta_order(N, rank), computed off this
      // path)
      const op::CtaOrder order = op::cta_order_of(a.n_tokens, a.otab[rank]);
      if (pt == 32 && a.order_out != nullptr)
        *a.order_out = order.packed;
#pragma unroll 1
      for (int kk = 0; kk < op::kOprojL2PrefetchUnits && a.wo_pages != nullptr; ++kk) {
        const int p = order.pos(kk);
        if (p >= op::oproj_units(a.n_tokens))
          break;
        const op::OprojUnit u = op::unit_at_order(a.n_tokens, p);
        const ug::UnitPages up = op::unit_wo_pages(u);
        const uint8_t *pg = a.wo_pages + ug::table_page_off(up.tile, up.page0, ug::kWoPages);
        // the prefetch depth by finish rank (kOprojL2PrefetchPagesEarly / Late above)
        const bool early_rank = a.n_tokens % op::kGrid != 0 && rank < op::early_cluster(a.n_tokens);
        const int cap = early_rank ? kOprojL2PrefetchPagesEarly : kOprojL2PrefetchPagesLate;
        const int np = up.npages < cap ? up.npages : cap;
        if (pt - 32 < np)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pg + size_t(pt - 32) *
                                                                                   ug::kPageBytes),
                       "r"(ug::kPageBytes)
                       : "memory");
      }
    }
  }
  // end marker: one more slot, no gather
  {
    const int slot = int(j % uint32_t(C::kPanelSlots));
    if (j >= uint32_t(C::kPanelSlots)) // every reader's release of the slot (above)
      mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
    if (pt == 0) {
      sm.info(slot)->flags = kEnd;
      mbar_arrive(sm.bar(kBPanelFull + slot));
    }
  }
  // drain: the issuer's tcgen05.commit arrivals nobody else waits for -- panel_empty of the last
  // kPanelSlots tiles (the end marker above waited the one of tile j - kPanelSlots) -- land before
  // the item barriers are invalidated and their bytes repurposed (the phase's CTA barrier follows);
  // the planner drains the q_empty ones
  if (pt == 0) {
    for (uint32_t jj = j > uint32_t(C::kPanelSlots) ? j - uint32_t(C::kPanelSlots) : 0u; jj < j;
         ++jj)
      mbar_wait(sm.bar(kBPanelEmpty + int(jj % uint32_t(C::kPanelSlots))),
                (jj / uint32_t(C::kPanelSlots)) & 1u);
  }
}

// =====================================================================================================================
// MMA issuer (warp 11; one elected lane runs the loop, issuer_run_one).
// =====================================================================================================================
// Layer MMA issuer, one thread: the issuer warp's elected lane alone runs the tile loop (the
// other 31 lanes wait at the warp's __syncwarp after it), with one copy of the QK and the PV issue:
// iteration j issues QK(j) and then, for j > 0, PV(j - 1), so QK(j + 1) always precedes PV(j);
// when tile j is the end marker (no QK) the loop ends after PV(j - 1). The issuer waits (blocking
// try_wait, no test polling) for tile j's panel and, for an item's first tile, its Q^T, issues
// QK(j), then waits for the P^T of tile j - 1 and issues PV(j - 1). It does not test both inputs
// and issue whichever is ready first: repeated tests of a panel barrier whose TMA bytes are still
// landing take issue slots, and a PV could then enter the tensor pipe ahead of the next QK, in
// front of the softmax's next S^T. Liveness: QK(j)'s panel needs only panel_empty of tile j - 5
// (released after PV(j - 5), issued earlier) and the tile warps; its Q^T only the planner;
// PV(j - 1) only the softmax warps' P^T of tile j - 1, whose S^T came from QK(j - 1), issued
// earlier. QK(j) writes S^T buffer j mod kNB, whose last reader (the softmax of tile j - kNB)
// fenced its loads before its pt_full arrival, which PV(j - kNB) waited. Tile j's slot and buffer
// j mod 5 and parity (j / 5) & 1 are carried from tile to tile. Inside an item the tile's flags
// follow from the issuer's count of the item's remaining tiles (iq_rem); at an item's first tile
// (iq_rem = 0) one volatile shared load of the planner's ring entry qi mod kIssuerQ gives the
// item's tile count, or 0 for the end. The item's Q^T buffer comes from the issuer's own count of
// first tiles, qi: the planner loads the Q^T of its items with tiles in claim order into buffer
// qitem mod kNQ (one load per item with tiles; a count-0 selection loads none and publishes no
// tile), so the buffer of a first tile is qi mod kNQ (before the increment) and of any later tile
// of the item (qi - 1) mod kNQ, without a shared load (TileInfo::qb is not written).
template <class C>
__device__ __forceinline__ void issuer_run_one(const Smem<C> &sm, uint32_t tmem) {
  static_assert(C::kLayer && C::kNB == C::kPanelSlots && C::kNQ == 2,
                "the layer's slots, two Q^T buffers");
  // QK over the Q^T rows 0..23 only (N = 24, a multiple of 8 covering the kHeadsMax <= 20 head
  // columns): S^T columns 0..19 are the same dot products, columns 20..23 unused, 24..31 of the
  // buffer never written nor read (the softmax loads columns 0..19); a quarter less B operand
  // traffic per QK
  static_assert(kHeadsMax <= 24, "layer: the QK columns cover the heads");
  constexpr uint32_t kIdQk = idesc_f8(128, 24, false, false);
  constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
  constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
  constexpr uint32_t kHiA = sdesc_hi(1024u, 2u), kHiB = sdesc_hi(1024u, 2u);
  constexpr uint32_t kHiV = sdesc_hi(1024u, 2u), kHiP = sdesc_hi(256u, 6u);
  const uint32_t blo0 = sdesc_lo(sm.qt_s(0), 16u);
  uint32_t qi = 0u;             // items with tiles whose first tile was issued
  int iq_rem = 0;               // tiles of the current item not yet issued
  int slot = 0, pslot = 0;      // tile j's slot, tile j - 1's
  uint32_t par = 0u, ppar = 0u; // their parities
  for (uint32_t j = 0;; ++j) {
    // QK(j)
    bool more = true;
    {
      uint32_t alo = sdesc_lo(sm.panel_s(slot), 16u), d = tmem + C::tm_s(slot);
      asm volatile("" : "+r"(alo), "+r"(d));
      mbar_wait(sm.bar(kBPanelFull + slot), par);
      bool first = false;
      if (iq_rem == 0) {
        int n;
        asm volatile("ld.volatile.shared.s32 %0, [%1];"
                     : "=r"(n)
                     : "r"(sm.base_s + C::kTileFlagOff + 4u * (qi % uint32_t(kIssuerQ)))
                     : "memory");
        if (n == 0)
          more = false;
        iq_rem = n;
        first = true;
      }
      if (more) {
        const bool last = iq_rem == 1;
        --iq_rem;
        const uint32_t qb =
            (first ? qi : qi + 1u) & 1u; // qi mod 2 at a first tile, (qi - 1) mod 2 after
        if (first) {
          mbar_wait(sm.bar(kBQFull + int(qb)), (qi >> 1) & 1u);
          ++qi;
        }
        tc_fence_after();
        mma_qk8_w(d, alo, kHiA, blo0 + qb * (C::kQtBytes >> 4), kHiB, kIdQk, kRegionBytes >> 4,
                  (uint32_t(C::kNCol) * 128u) >> 4);
        tc_commit(sm.bar(kBSFull + slot));
        if (last)
          tc_commit(sm.bar(kBQEmpty + int(qb)));
      }
    }
    // PV(j - 1)
    if (j > 0u) {
      uint32_t vlo = sdesc_lo(sm.panel_s(pslot), kRegionBytes),
               plo = sdesc_lo(sm.pt_s(pslot), 4096u);
      uint32_t d128 = tmem + C::tm_o128(pslot), d64 = tmem + C::tm_o64(pslot);
      asm volatile("" : "+r"(vlo), "+r"(plo), "+r"(d128), "+r"(d64));
      mbar_wait(sm.bar(kBPtFull + pslot), ppar);
      // the async-proxy fence of the softmax warps' P^T stores, after the acquire of their
      // pt_full arrivals
      fence_proxy_async_smem();
      tc_fence_after();
      mma_pv8_w(d128, d64, vlo + (kRegionBytes >> 4), kHiV, plo, kHiP, kIdPv128, kIdPv64,
                (kRegionBytes + 3u * 4096u - 64u) >> 4);
      // the slot's release first (it gates the gather of tile j + 4, on the tile period's chain),
      // then the merge's o_full: two commits of the same MMAs
      tc_commit(sm.bar(kBPanelEmpty + pslot));
      tc_commit(sm.bar(kBOFull + pslot));
    }
    if (!more)
      break;
    pslot = slot;
    ppar = par;
    if (++slot == C::kNB) {
      slot = 0;
      par ^= 1u;
    }
  }
}

template <class C>
__device__ void issuer_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem) {
  // the issuing lane, elected once while the whole issuer warp is converged
  const bool issuer_lane = elect_one();
  // the last PROJ epilogue's tensor memory loads (consumer warps 0..3, after the phase boundary)
  // precede every MMA of the items (their S^T / O^T columns overlap the PROJ accumulators)
  if (a.proj_epi_bar != 0u) {
    mbar_wait(a.proj_epi_bar, 0u);
    tc_fence_after();
  }
  // the elected lane alone runs the tile loop (issuer_run_one: QK(j + 1) ahead of PV(j),
  // kItemIssueAhead); the warp reconverges after it
  static_assert(::m3ia::tp7m_policy::kItemIssueAhead != 0,
                "the layer issues QK(j + 1) ahead of PV(j)");
  if (issuer_lane)
    issuer_run_one<C>(sm, tmem);
  __syncwarp();
}

// =====================================================================================================================
// WG0: softmax (warps 0..3; lane = key 32 w + lane).
// =====================================================================================================================
// The softmax warp that makes the layer softmax's per-tile single-warp stores and arrival --
// buffer b's header and mc row (before its p_full arrival, which WG1 waits with every softmax
// warp's) and the slot's panel_empty release after the WG0 barrier (which orders every softmax
// warp's TileInfo loads before it) -- warp 0. Which warp makes the stores and the arrival, not what
// they are: bitwise the same for any choice.
constexpr int kSmxW = 0;
template <class C>
__device__ void softmax_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                             int lane, int cta) {
  const int key = warp * 32 + lane, e = key >> 4, r = key & 15;
  // tile j's slot / buffer j mod kNB (kNB == kPanelSlots) and phase parity (j / kNB) & 1 carried
  // from tile to tile (the next tile's formed at the head, off the waits), instead of a division of
  // j ahead of the first wait
  static_assert(C::kNB == C::kPanelSlots, "layer: one slot and buffer index per tile");
  uint32_t sr_idx = 0u, sr_par = 0u;
  // the next tile's TileInfo fields, loaded during the previous tile (right after its WG0 barrier)
  // once its panel_full test passed (pf_ok: this lane's test succeeded and the values below are
  // that tile's)
  int pf_past = 0, pf_tok = 0, pf_flags = 0, pf_unit = 0, pf_blk = -1;
  bool pf_ok = false;
  for (uint32_t j = 0;; ++j) {
    const int slot = int(sr_idx), b = int(sr_idx);
    const uint32_t par = sr_par;
    if (++sr_idx == uint32_t(C::kNB)) {
      sr_idx = 0u;
      sr_par ^= 1u;
    }
    // a lane that loaded this tile's TileInfo during the previous tile (after that tile's WG0
    // barrier; its panel_full test passed there: acquire, so the tile warps' TileInfo stores are
    // visible) neither waits nor loads again
    if (!pf_ok)
      mbar_wait(sm.bar(kBPanelFull + slot), par);
    // every TileInfo field of the tile in one shared memory round trip, before the end-marker test
    // (volatile loads stay ahead of the branch; the end marker's TileInfo is the slot's, valid
    // memory, its other fields unused); the segment g, req and tok of the header have no reader at
    // G = 1 (every N of this instance) and are not loaded
    int flags, ti_past = 0, ti_blk = -1, ti_tok0 = 0, ti_unit0 = 0;
    if (pf_ok) {
      flags = pf_flags;
      ti_past = pf_past;
      ti_tok0 = pf_tok;
      ti_unit0 = pf_unit;
      ti_blk = pf_blk;
    } else {
      const uint32_t ia = sm.info_s(slot);
      asm volatile("ld.volatile.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(ti_past), "=r"(ti_tok0), "=r"(flags), "=r"(ti_unit0)
                   : "r"(ia)
                   : "memory");
      asm volatile("ld.volatile.shared.s32 %0, [%1];"
                   : "=r"(ti_blk)
                   : "r"(ia + 32u + 4u * uint32_t(e))
                   : "memory");
    }
    // the tile's s_full phase tested (non-blocking test_wait, acquire on success) while the
    // TileInfo loads are in flight, so that the blocking wait below runs only when QK(j) has not
    // completed yet; the end marker's phase never completes (no QK) and its test result is not used
    uint32_t s_ok = 0u;
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], "
                 "%2;\n\tselp.u32 %0, 1, 0, "
                 "P1;\n\t}"
                 : "=r"(s_ok)
                 : "r"(sm.bar(kBSFull + b)), "r"(par)
                 : "memory");
    static_assert(
        offsetof(TileInfo, past) == 0 && offsetof(TileInfo, tok) == 4 &&
            offsetof(TileInfo, flags) == 8 && offsetof(TileInfo, unit) == 12 &&
            offsetof(TileInfo, g) == 16 && offsetof(TileInfo, qb) == 20 &&
            offsetof(TileInfo, req) == 24 && offsetof(TileInfo, blk) == 32,
        "the softmax's TileInfo loads: past, tok, flags, unit at 0, g at 16, req at 24, blk at 32");
    // buffer b of tile j - kNB merged (P^T and header of b are free): waited before the first write
    // into them, after the tile's s_full wait and the issue of its S^T TMEM loads, before
    // tcgen05.wait::ld (below)
    const auto wait_o_free = [&]() {
      if (j >= uint32_t(C::kNB))
        mbar_wait(sm.bar(kBOFree + b), par ^ 1u); // ((j / kNB) - 1) & 1
    };
    if (flags & kEnd) {
      wait_o_free();
      if (warp == kSmxW && lane == 0)
        sm.hdr(b)->flags = kEnd;
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(kBPFull + b));
      break;
    }
    const int past = ti_past, blk = ti_blk;
    // every TileInfo field the tile needs, read before the WG0 barrier of the column maxima (warp
    // kSmxW's panel_empty arrival after it is the four warps' explicit release of the slot's
    // TileInfo, which the tile warps wait before they rewrite it for a later tile) and before this
    // warp's P^T arrival
    const int ti_tok = ti_tok0, ti_unit = ti_unit0;
    const int pos = blk * kBlockRows + r;
    // the token's own bound pos <= past + ti_tok below implies pos <= past + 7 (ti_tok = unit %
    // kTokPerReq), so only the block test stays here
    const bool key_ok = blk >= 0;
    if (!__all_sync(0xffffffffu, s_ok != 0u))
      mbar_wait(sm.bar(kBSFull + b), par);
    tc_fence_after();
    const uint32_t s_t = tmem_at(tmem + C::tm_s(b), warp, 0u);
    const uint32_t pt = sm.pt_s(b);
    for (int ch = 0; ch < C::kChunks; ++ch) {
      float s[32];
      // the 20 columns that can hold a head (kHeadsMax <= 20); the rest never valid
      static_assert(kHeadsMax <= 20, "layer: head columns 0..19");
      float s16[16], s4[4];
      tmem_ld_x16(s_t, s16);
      tmem_ld_x4(s_t + 16u, s4);
      // buffer b of tile j - kNB merged, waited here, after the S^T loads were issued (S^T(b) is
      // not guarded by o_free) so that its latency overlaps theirs (the phase has normally
      // completed: WG1 is at most a few tiles behind), and off the chain between the exponentials
      // and the P^T stores; every write into buffer b's P^T and header still follows it
      wait_o_free();
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; ++i)
        s[i] = i < 16 ? s16[i] : (i < 20 ? s4[i - 16] : -INFINITY);
      // no s_free arrival (the issuer's QK(j + kNB) follows its wait for pt_full of a later tile of
      // this warp)
      if (ch == C::kChunks - 1)
        tc_fence_before();
      // one key predicate kv for the 20 columns that can hold a head (a.heads >= kLayerMainHeads =
      // 16 of them are the rank's). Every head column gets kv; a column heads <= i < 20 (no head of
      // this rank) keeps its S (a zero Q^T row: S = 0) for a valid key instead of -inf, a finite
      // value that no head column uses: each column's maximum, exponentials, sum, P^T column, O^T
      // column and merge state are its own, and the O image / stash take only columns < heads
      // (col_valid). Columns 20..31: -inf.
      static_assert(kHeadsMax <= 20 && kLayerMainHeads > 0,
                    "layer: head columns 0..19; a.heads > 0");
      const bool kv = key_ok && pos <= past + ti_tok;
      // a warp whose 32 keys are all valid (most tiles) keeps the loaded S (the select is then the
      // identity, and columns 20..31 are -inf from the load above): bitwise the same
      if (!__all_sync(0xffffffffu, kv)) {
#pragma unroll
        for (int i = 0; i < 20; ++i)
          s[i] = kv ? s[i] : -INFINITY;
      }
      // rmax by tile parity (one WG0 barrier per tile), rsum by buffer (read by WG1 after p_full)
      float *rmax = sm.red(0, int(j & 1u));
      float *rsum_even = sm.red(1, b), *rsum_odd = sm.red(1, b, 1);
      // the warp's column maxima by redux (the maximum is exact: the transposed butterfly's value),
      // the columns past kHeadsMax -inf; lanes 0..4 store the 20 head columns into rmax (below)
      float mw[32];
#pragma unroll
      for (int i = 0; i < 32; ++i)
        mw[i] = i < kHeadsMax ? warp_max(s[i]) : -INFINITY;
      // lane k < 5 stores the quad of columns 4 k .. 4 k + 3 (one 16-B store on each of five lanes
      // rather than five on lane 0: the shared memory pipe bounds the item loop): the quad picked
      // from the warp-uniform maxima by a depth-3 select tree on the lane bits (no serial chain);
      // the 20 columns that can hold a head (columns 20..31: never read for a head)
      {
        const bool l0 = (lane & 1) != 0, l1 = (lane & 2) != 0, l2 = (lane & 4) != 0;
        float qv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float a01 = l0 ? mw[4 + c] : mw[c], a23 = l0 ? mw[12 + c] : mw[8 + c];
          const float b03 = l1 ? a23 : a01;
          qv[c] = l2 ? mw[16 + c] : b03;
        }
        if (lane < 5)
          reinterpret_cast<float4 *>(rmax + warp * 32)[lane] =
              make_float4(qv[0], qv[1], qv[2], qv[3]);
      }
      named_sync(kBarWg0, 128);
      {
        // the next tile's (slot sr_idx, parity sr_par: advanced at this tile's head) TileInfo now,
        // when its panel_full phase already completed (a non-blocking test, acquire on success;
        // the gathers run several tiles ahead, so it normally has): right after this tile's WG0
        // barrier, so that the test's and loads' latency lies under this tile's column-max loads
        // and exponentials, not between its p_full arrival and the next tile's S^T loads. The
        // slot's TileInfo is rewritten only for tile j + 1 + kPanelSlots, after panel_empty of tile
        // j + 1, whose softmax arrival follows that tile's WG0 barrier, after these values' use.
        uint32_t ok;
        asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], "
                     "%2;\n\tselp.u32 %0, 1, 0, "
                     "P1;\n\t}"
                     : "=r"(ok)
                     : "r"(sm.bar(kBPanelFull + int(sr_idx))), "r"(sr_par)
                     : "memory");
        pf_ok = ok != 0u;
        if (pf_ok) {
          const uint32_t ia = sm.info_s(int(sr_idx));
          asm volatile("ld.volatile.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(pf_past), "=r"(pf_tok), "=r"(pf_flags), "=r"(pf_unit)
                       : "r"(ia)
                       : "memory");
          asm volatile("ld.volatile.shared.s32 %0, [%1];"
                       : "=r"(pf_blk)
                       : "r"(ia + 32u + 4u * uint32_t(e))
                       : "memory");
        }
      }
      // the softmax warps' consumer release of the slot's TileInfo (one of panel_empty's
      // kPanelEmptyLayerArrivals) is made by warp kSmxW lane 0 after its pt_full arrival below,
      // off the s_full -> pt_full section: every lane of the four warps loaded the tile's TileInfo
      // fields at the tile's start, before this named barrier, which orders those loads before
      // that later arrival (release.cta). Lanes 20..31 hold no head (WG0 stores the 20 head
      // columns of rmax only): m = -inf, nothing read
      const float m = lane < 20 ? fmaxf(fmaxf(rmax[lane], rmax[32 + lane]),
                                        fmaxf(rmax[64 + lane], rmax[96 + lane]))
                                : -INFINITY;
      // a column without a valid key (m = -inf) takes mc = 0, so ex2(s c - mc) = ex2(-inf) = 0
      // needs no select (its l is 0: the merge ignores its mc)
      const float mc = m == -INFINITY ? 0.f : __fmul_rn(m, a.c);
      // every column's mc to every lane through the warp's own smem row of tile parity j & 1 (five
      // 16-B broadcast loads)
      float mcv[20];
      {
        // the warp's row of tile parity j & 1: the row's previous readers are the warp's lanes at
        // tile j - 2, whose reads precede (program order) their arrival at tile j - 1's __syncwarp
        // below, so no __syncwarp before the store
        float *mrow = sm.mcw(warp, int(j & 1u));
        mrow[lane] = mc;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 5; ++i) {
          const float4 v4 = reinterpret_cast<const float4 *>(mrow)[i];
          mcv[4 * i] = v4.x;
          mcv[4 * i + 1] = v4.y;
          mcv[4 * i + 2] = v4.z;
          mcv[4 * i + 3] = v4.w;
        }
      }
      uint32_t w[8];
      // the head columns' FP32 exponentials as pairs (fx2: column 2 k low, 2 k + 1 high)
      uint64_t pp[(kHeadsMax + 1) / 2];
      // the 20 head columns (kHeadsMax = 20: no padding column) as five P^T words of four E4M3
      // codes; columns 20..31 never hold a head (their codes 0). Per column pair: RN(RN(s c) - mc)
      // by one mul.rn.f32x2 and one sub.rn.f32x2 (each lane's value the scalar __fmul_rn /
      // __fsub_rn: the whole-range kernel's argument), p = ex2.approx.ftz.f32 of each
      // FP32 argument (tc_exp2: the whole-range kernel's exponential; a masked key's s = -inf
      // gives ex2(-inf) = +0), the pair's E4M3 codes from the FP32 p (cvt.rn.satfinite.e4m3x2.f32,
      // e4m3x2_from_f32): the codes of columns 4 k, 4 k + 1 in the low half of word k, 4 k + 2,
      // 4 k + 3 in the high half
      static_assert(kHeadsMax == 20, "layer: five words of head columns, no padding column");
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        uint32_t hep[2];
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
          const int i = 4 * k + 2 * h2;
          const uint64_t arg =
              fx2_sub(fx2_mul(fx2(s[i], s[i + 1]), fx2(a.c, a.c)), fx2(mcv[i], mcv[i + 1]));
          const float p0 = tc_exp2(fx2_lo(arg)), p1 = tc_exp2(fx2_hi(arg));
          pp[i >> 1] = fx2(p0, p1);
          hep[h2] = e4m3x2_from_f32(p0, p1);
        }
        w[k] = hep[0] | (hep[1] << 16);
      }
      w[5] = 0u;
      w[6] = 0u;
      w[7] = 0u;
      const uint32_t prow = pt + uint32_t(ch) * 4096u;
      sts_128(prow + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
      sts_128(prow + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
      // P^T of the tile (one chunk) to the PV before the column sums. No proxy fence here: the
      // async-proxy fence for these generic P^T stores is the MMA issuer's, after its pt_full wait
      // and before the PV MMAs (issuer_run_one): the stores precede this warp's __syncwarp and lane
      // 0's pt_full arrival (release.cta), which the issuer's wait acquires, so that fence lies on
      // the base causality path from every store to the PV's reads (the memory model's
      // proxy-preserved causality order)
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(kBPtFull + b));
      // the header of buffer b for WG1 after the P^T's pt_full arrival (off the P^T's path to the
      // PV): written after o_free(b) (waited above: WG1 read the old header before it) and before
      // this lane's p_full arrival below, which WG1 waits before it reads the header
      if (warp == kSmxW && lane == 0) {
        ItemHdr *hd = sm.hdr(b);
        // flags and unit as one 8-B store (g, req, tok: no reader at G = 1)
        static_assert(offsetof(ItemHdr, flags) == 0 && offsetof(ItemHdr, unit) == 4 &&
                          alignof(ItemHdr) >= 4 && sizeof(ItemHdr) == 32,
                      "the layer header's flags / unit as one 8-B store");
        *reinterpret_cast<int2 *>(hd) = make_int2(flags, ti_unit);
        // the softmax warps' release of the slot's TileInfo (see the WG0 barrier above), after
        // this warp's P^T arrival: the slot's panel_empty phase also needs PV(j)'s commit, issued
        // only after pt_full(b) completes, so the later arrival never delays the phase; it leaves
        // the s_full -> pt_full section of the tile period's chain
        mbar_arrive(sm.bar(kBPanelEmpty + slot));
      }
      // lane L's FP32 partial pair e0 into slot L of the warp's two rsum rows (the even column's
      // and the odd column's; every slot written), e1 of lanes 0..3 and 16..19 into floats
      // (lane & 3) + 4 b4 (even column) and 8 + that (odd column) of the warp's e1 row
      {
        const E01 q = xsum20_quarter(pp, lane);
        rsum_even[warp * 32 + lane] = fx2_lo(q.e0);
        rsum_odd[warp * 32 + lane] = fx2_hi(q.e0);
        if ((lane & 12) == 0) {
          float *e1 = sm.e1row(b) + warp * 32 + (lane & 3) + ((lane >> 2) & 4);
          e1[0] = fx2_lo(q.e1);
          e1[8] = fx2_hi(q.e1);
        }
      }
      // the column sums, coefficients and merge state are formed by the merge warps from rsum and
      // mc of buffer b
      static_assert(C::kChunks == 1, "layer: one chunk");
      // mcb carries -inf for a column without a valid key (its mc is 0 for the exponentials): the
      // merge's liveness test reads it from mcb alone
      if (warp == kSmxW)
        sm.mcb(b)[lane] = m == -INFINITY ? -INFINITY : mc;
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBPFull + b));
  }
}

// =====================================================================================================================
// WG1: merge (warps 4..7; quarter q = warp - 4; dims 64 + 32 q + lane of the M128 O^T and 16 q +
// lane, lane < 16, of the M64 O^T).
// =====================================================================================================================
// The merge warp (quarter q) that forms the per-tile coefficients of the layer merge for all
// four merge warps: warp 4 + kCoefQ = warp 6, on the SM sub-partition (warp % 4) whose producer
// warp is the planner (warp 10), the producer role with the least per-tile work (the tile warps 8 /
// 9 and the MMA issuer 11 issue every tile)
constexpr int kCoefQ = 2;
template <class C>
__device__ void merge_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp, int lane,
                           int cta) {
  const int q = warp - 4;
  const int d128 = 64 + 32 * q + lane;
  float st_m = -INFINITY,
        st_w = 0.f; // the merge state of column lane (maintained by merge warp kCoefQ only)
  // warp kCoefQ: the tile's partial sums, liveness, a, c and new maximum, carried from the
  // coefficient stores (before the WG1 barrier) to the W update (after the tile's accumulation)
  float lv_rs0 = 0.f, lv_rs1 = 0.f, lv_rs2 = 0.f, lv_rs3 = 0.f, lv_ca = 1.f, lv_cc = 0.f,
        lv_mn = -INFINITY;
  bool lv_live = false;
  // the item's running accumulator in registers: dim d128 of the columns 0..19, and the
  // 16x64b cells of dims 0..63 (dim e64 = 16 q + (lane >> 2) + 8 (lane & 1), of the columns 2 k +
  // h64, k < 10)
  float racc[20], racc64[10];
  const int h64 = (lane >> 1) & 1, e64 = 16 * q + (lane >> 2) + 8 * (lane & 1);
  // warp kCoefQ: the lane's partial-row address for buffer 0, softmax warp 0 (the rsum row of the
  // column's parity, or the e1 row for the pairs 1 and 6), formed once
  uint32_t quarter_sum_lane_s = 0u;
  {
    const int cl = lane < 20 ? lane : 0;
    const uint32_t odd = uint32_t(cl & 1);
    quarter_sum_lane_s =
        (quarter_sum_in_e1(cl) ? sm.base_s + C::kPlanOff + 32u * odd
                               : sm.base_s + C::kRedOff + 1024u + odd * uint32_t(C::kNB) * 512u) +
        4u * uint32_t(quarter_sum_off(cl));
  }
  // tile j's buffer j mod kNB and phase parity (j / kNB) & 1 carried from tile to tile
  uint32_t sr_idx = 0u, sr_par = 0u;
  for (uint32_t j = 0;; ++j) {
    const int b = int(sr_idx);
    const uint32_t par = sr_par;
    if (++sr_idx == uint32_t(C::kNB)) {
      sr_idx = 0u;
      sr_par ^= 1u;
    }
    mbar_wait(sm.bar(kBPFull + b), par);
    // warp kCoefQ: the column's mc (mcb, volatile) issued with the header's load, ahead
    // of the end-marker test (one shared memory round trip on the coefficient path instead of the
    // header's and then mc's; an end marker's mcb is the buffer's, valid memory, and not used)
    float mcl = 0.f;
    if (q == kCoefQ)
      asm volatile("ld.volatile.shared.f32 %0, [%1];"
                   : "=f"(mcl)
                   : "r"(sm.mcb_s(b) + 4u * uint32_t(lane))
                   : "memory");
    const ItemHdr hd = *sm.hdr(b);
    if (hd.flags & kEnd)
      break;
    const bool first = (hd.flags & kFirst) != 0, last = (hd.flags & kLast) != 0;
    // the coefficients a, c of buffer b (lane = column) are formed by one merge warp,
    // kCoefQ, into the shared row of the tile's parity (coefw(j & 1)); the merge state (M, W: that
    // warp's registers) is stepped after the tile's accumulation and W stored at an item's last
    // tile; every merge warp reads a, c after the WG1 barrier that follows its O^T loads below
    if (q == kCoefQ) {
      // unnormalized online softmax: the state of column lane is the running maximum M of
      // the live tiles' mc and W = sum over those tiles of l 2^(mc - M); a live tile (a valid
      // key: mcb != -inf) with Mn = max(M, mc) scales the accumulator by a = 2^(M - Mn) (0
      // before the item's first live tile) and adds c O^T with c = 2^(mc - Mn), so acc = sum over
      // the tiles of 2^(mc - M) O^T and the item's result is acc / W
      // the column's mc: loaded with the header above. The four FP32 partials of the column per
      // softmax warp (one 16-B load each, from the rsum row of the column's parity or the e1 row,
      // loaded with mc) and the butterfly's two last levels t = RN(RN(p0 + p2) + RN(p1 + p3)) (one
      // add.rn.f32x2 of the pairs (p0, p1), (p2, p3), then one add.rn): each softmax warp's FP32
      // sum over its 32 keys (lanes >= 20: no column); the four-warp FP32 total follows the
      // coefficient stores
      {
        // the lane's constant row address (quarter_sum_lane_s, formed before the loop) plus 512 b
        // + 128 w: the rsum and e1 rows share their strides, so no per-tile address selects
        const uint32_t pb_s = quarter_sum_lane_s + 512u * uint32_t(b);
        float pw[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          uint64_t p01, p23;
          asm volatile("ld.shared.v2.b64 {%0, %1}, [%2];"
                       : "=l"(p01), "=l"(p23)
                       : "r"(pb_s + 128u * uint32_t(w))
                       : "memory");
          const uint64_t t = fx2_add(p01, p23);
          pw[w] = __fadd_rn(fx2_lo(t), fx2_hi(t));
        }
        lv_rs0 = pw[0];
        lv_rs1 = pw[1];
        lv_rs2 = pw[2];
        lv_rs3 = pw[3];
      }
      if (first) {
        st_m = -INFINITY;
        st_w = 0.f;
      }
      // a live column (a valid key: m > -inf, mcb = mc; its column sum l >= 1 since the
      // maximum's exponential is 1) is told by mcb alone, so a and c do not wait for the sum's
      // adds; l joins W after the stores (the live columns are those with l >= 0.5)
      const bool live = mcl != -INFINITY;
      float ca = 1.f, cc = 0.f, Mn = st_m; // a dead tile leaves the state
      if (live) {
        Mn = fmaxf(st_m, mcl);
        // one exponential: the larger of M, mc takes coefficient 1 and the smaller 2^(min - Mn)
        // (tc_exp2, ex2.approx.ftz.f32, of that difference; 2^(-inf) = 0 is not used: M = -inf
        // gives a = 0)
        const float e = tc_exp2(__fsub_rn(fminf(st_m, mcl), Mn));
        ca = st_m == -INFINITY ? 0.f : (st_m == Mn ? 1.f : e);
        cc = mcl == Mn ? 1.f : e;
      }
      // row j & 1 was last read at tile j - 2, before every merge warp's WG1 barrier of tile j -
      // 1 (which this warp passed): no other wait is needed before it is rewritten (W follows at
      // an item's last tile, below)
      if (lane < C::kCoefWCols) {
        float *cw = sm.coefw(int(j & 1u));
        cw[lane] = ca;
        cw[C::kCoefWCols + lane] = cc;
      }
      // W (and M) are stepped after the tile's accumulation, off the path to the WG1 barrier (W
      // is read only at the item's last tile, for the item's division); at an item's last tile W is
      // stepped here instead (the same operations and values) and stored with a and c ahead of the
      // per-tile WG1 barrier, so no extra barrier precedes its reads
      lv_live = live;
      lv_ca = ca;
      lv_cc = cc;
      lv_mn = Mn;
      if (last) {
        if (live) {
          const float l = __fadd_rn(__fadd_rn(__fadd_rn(lv_rs0, lv_rs1), lv_rs2), lv_rs3);
          st_w = __fadd_rn(__fmul_rn(st_w, ca), __fmul_rn(l, cc));
          st_m = Mn;
        }
        lv_live = false; // stepped
        // the item's W by column (W >= 1 for a live item, as its maximum tile's l >= 1; 0 for a
        // column without a live tile), the divisor of the merge warps' merged_value
        if (lane < C::kCoefWCols)
          sm.coefw(int(j & 1u))[C::kCoefWWeight + lane] = st_w;
      }
    }
    mbar_wait(sm.bar(kBOFull + b), par);
    tc_fence_after();
    const uint32_t o128 = tmem_at(tmem + C::tm_o128(b), q, 0u),
                   o64 = tmem_at(tmem + C::tm_o64(b), q, 0u);
    static_assert(C::kNCol == 32 && kHeadsMax <= 20, "layer: columns 0..19");
    // O^T of the tile: columns 0..19 of dims 64..191 (32x32b) and of dims 0..63 (16x64b: every
    // lane holds ten cells), one wait; the buffer is then free for tile j + kNB (WG1 read its
    // coefficients, header and P^T-side data before o_full), so o_free goes out before the
    // arithmetic
    float pa[16], pb[4], qa[8], qb[2];
    tmem_ld_x16(o128, pa);
    tmem_ld_x4(o128 + 16u, pb);
    tmem_ld_16x64b_x8(o64, qa);
    tmem_ld_16x64b_x2(o64 + 16u, qb);
    tc_ld_wait();
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBOFree + b));
    // warp kCoefQ's stores of row j & 1 precede its arrival at this barrier; every merge
    // warp's reads of the row follow it (and precede its arrival at the barrier of tile j + 1,
    // before which the row is not rewritten)
    named_sync(kBarWg1, 128);
    // the coefficients in pairs (two-lane arithmetic): columns (2 i, 2 i + 1) of dims 64..191,
    // the 16x64b cells (k = 2 m, 2 m + 1) of dims 0..63 (columns 4 m + h64, 4 m + 2 + h64)
    const float *cw = sm.coefw(int(j & 1u));
    const float2 *cxa = reinterpret_cast<const float2 *>(cw),
                 *cxc = reinterpret_cast<const float2 *>(cw + C::kCoefWCols);
    const float *crw = cw + C::kCoefWWeight;
    // the coefficient rows as 16-B vectors (every row starts 16-B aligned: kCoefWOff rounded to
    // 16, kCoefWWarp = 432, rows of 80 B; static_assert): a / c of columns 0..19 as five 16-B
    // loads each; the same values as the float2 reads
    float2 ka2[10], kc2[10], pa2[5], pc2[5];
    {
      const float4 *ca4 = reinterpret_cast<const float4 *>(cxa),
                   *cc4 = reinterpret_cast<const float4 *>(cxc);
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const float4 va = ca4[k], vc = cc4[k];
        ka2[2 * k] = make_float2(va.x, va.y);
        ka2[2 * k + 1] = make_float2(va.z, va.w);
        kc2[2 * k] = make_float2(vc.x, vc.y);
        kc2[2 * k + 1] = make_float2(vc.z, vc.w);
      }
      // the cells (k = 2 m, 2 m + 1) of dims 0..63 take columns 4 m + h64 and 4 m + 2 + h64: the
      // h64 halves of the column pairs (4 m, 4 m + 1) and (4 m + 2, 4 m + 3) already in
      // registers, selected without shared memory
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        pa2[m] = make_float2(h64 ? ka2[2 * m].y : ka2[2 * m].x,
                             h64 ? ka2[2 * m + 1].y : ka2[2 * m + 1].x);
        pc2[m] = make_float2(h64 ? kc2[2 * m].y : kc2[2 * m].x,
                             h64 ? kc2[2 * m + 1].y : kc2[2 * m + 1].x);
      }
    }
#pragma unroll
    for (int i = 0; i < 10; ++i) {
      const float o0 = i < 8 ? pa[i < 8 ? 2 * i : 0] : pb[i < 8 ? 0 : 2 * (i - 8)];
      const float o1 = i < 8 ? pa[i < 8 ? 2 * i + 1 : 0] : pb[i < 8 ? 0 : 2 * (i - 8) + 1];
      umerge_cells2(racc[2 * i], racc[2 * i + 1], o0, o1, ka2[i], kc2[i], first);
    }
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      const float o0 = m < 4 ? qa[m < 4 ? 2 * m : 0] : qb[0],
                  o1 = m < 4 ? qa[m < 4 ? 2 * m + 1 : 0] : qb[1];
      umerge_cells2(racc64[2 * m], racc64[2 * m + 1], o0, o1, pa2[m], pc2[m], first);
    }
    // warp kCoefQ: the merge state W, M of column lane after the tile (W = RN(RN(W a) + RN(l
    // c)), l the FP32 sum of the four softmax warps' partials)
    if (q == kCoefQ && lv_live) {
      const float l = __fadd_rn(__fadd_rn(__fadd_rn(lv_rs0, lv_rs1), lv_rs2), lv_rs3);
      st_w = __fadd_rn(__fmul_rn(st_w, lv_ca), __fmul_rn(l, lv_cc));
      st_m = lv_mn;
    }
    if (!last)
      continue;
    // the item's W was stored by warp kCoefQ into row j & 1's W slots with a and c, before this
    // tile's WG1 barrier, which every merge warp passed before reading it (the row's next rewrite,
    // at tile j + 2, follows the epilogue's barriers). The item's result, the token's O image
    // straight from it (G = 1: the merge of the token's one segment record would be acc = fma(1,
    // o, +0), O = acc / 1, i.e. o with -0 as +0): the item's bf16 O into the padded stash ([20
    // head slots][6 groups][40 halfs]), a WG1 barrier, then one (head slot, 32-dim group) of the
    // token's O image per thread, quantized from the stash and stored straight to the image
    // (oimg_quant_store; no shared memory stage), a WG1 barrier, then warp 4 lane 0's release
    const OImgTok otk = oimg_tok(a.pv_main, hd.unit);
    uint16_t *eo = sm.ep_o();
    // the 20 columns' W into registers first (five 16-B loads of the row): ahead of
    // the stash stores below, which the compiler may not move them past (both are shared
    // memory), so that no store waits for a load's latency
    static_assert(C::kCoefWWeight % 4 == 0 && C::kCoefWOff % 16u == 0u && C::kCoefWWarp % 16u == 0u,
                  "the W row is 16-B aligned");
    float rw[20];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const float4 v4 = reinterpret_cast<const float4 *>(crw)[k];
      rw[4 * k] = v4.x;
      rw[4 * k + 1] = v4.y;
      rw[4 * k + 2] = v4.z;
      rw[4 * k + 3] = v4.w;
    }
    // O = merged_value(acc, W) per value (div.rn, 0 when W = 0: the whole-range kernel's form),
    // two columns per cvt.rn.bf16x2 (each half the scalar f32_to_bf16_bits), -0 stored as +0
#pragma unroll
    for (int i = 0; i < 20; i += 2) {
      uint32_t b2 = pack_bf16x2(merged_value(racc[i], rw[i]), merged_value(racc[i + 1], rw[i + 1]));
      // -0 as +0 in both halves by one add.rn.bf16x2 of (+0, +0): x + +0 = x exactly for every
      // finite x != -0, -0 + +0 = +0 (round to nearest)
      asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(b2) : "r"(0u));
      const uint16_t v0 = uint16_t(b2 & 0xffffu), v1 = uint16_t(b2 >> 16);
      // the rank's head slots only (col_valid): oimg_quant_store reads a slot's stash only for
      // those
      if (col_valid<C>(i, a.heads))
        eo[ep_idx(i, d128)] = v0;
      if (col_valid<C>(i + 1, a.heads))
        eo[ep_idx(i + 1, d128)] = v1;
    }
#pragma unroll
    for (int k2 = 0; k2 < 10; k2 += 2) {
      const int col0 = 2 * k2 + h64, col1 = col0 + 2;
      // columns 2 k2 + h64 and 2 k2 + 2 + h64 from the registers (compile-time indices,
      // h64 selected)
      const float w0 = h64 ? rw[2 * k2 + 1] : rw[2 * k2],
                  w1 = h64 ? rw[2 * k2 + 3] : rw[2 * k2 + 2];
      uint32_t b2 = pack_bf16x2(merged_value(racc64[k2], w0), merged_value(racc64[k2 + 1], w1));
      asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(b2) : "r"(0u)); // -0 as +0, both halves
      const uint16_t v0 = uint16_t(b2 & 0xffffu), v1 = uint16_t(b2 >> 16);
      if (col_valid<C>(col0, a.heads))
        eo[ep_idx(col0, e64)] = v0;
      if (col_valid<C>(col1, a.heads))
        eo[ep_idx(col1, e64)] = v1;
    }
    named_sync(kBarWg1, 128); // the item's whole O in the stash
    oimg_quant_store<C>(otk, eo, 32 * q + lane, a.heads);
    // every WG1 thread stored its part of the token's image and read the stash (the next item's
    // stash writes follow this barrier in every thread's program order)
    named_sync(kBarWg1, 128);
    if (q == 0 && lane == 0) {
      // after the group's barrier: both arrivals as asynchronous release adds
      // (red.async.release.gpu, each cumulative over the group's stores, ordered before this
      // lane by the barrier above): the merge warp does not wait for the stores to be
      // performed. The O-image word first: it gates the group's OPROJ units; the segment word
      // has no reader at G = 1
      red_async_release_gpu_add(a.oimg_cnt + hd.unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
      red_async_release_gpu_add(a.seg_cnt + hd.unit,
                                1u); // the token's one segment arrival (G = 1)
    }
  }
}

// =====================================================================================================================
// One CTA of the item phase. smem = the op scratch base, ring = the ring base (dynamic shared
// memory of the layer geometry). The caller provides a CTA-wide barrier after this returns on every
// thread before the TMEM is freed.
// =====================================================================================================================
template <class C>
__device__ void item_cta(const ItemArgs &a, uint8_t *smem, uint8_t *ring, uint32_t tmem, int cta,
                         int grid, int tid) {
  const Smem<C> sm = Smem<C>::make(smem, ring);
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < 4)
    softmax_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 8)
    merge_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 11) { // producer_split: tile warps 8, 9 and the planner warp 10
    if (warp < 10)
      tile_loop<C>(a, sm, cta, tid - 256);
    else
      planner_loop<C>(a, sm, cta, grid, lane);
  } else // the whole warp 11 enters (one elected lane runs the loop)
    issuer_loop<C>(a, sm, tmem);
  __syncwarp();
}
// Before the phase: threads 0 .. kBCount - 1 each initialize and fence one item barrier word; every
// thread: the Q^T padding rows (zero), then a CTA barrier by the caller.
template <class C> __device__ void item_setup(uint8_t *smem, int tid) {
  const Smem<C> sm = Smem<C>::make(smem, nullptr);
  // the item barriers: one word per thread, in parallel, with item_bar_count's counts (each
  // initializing thread fences its own initialization below; the caller's CTA barrier follows)
  if (tid < kBCount) {
    const uint32_t cnt = item_bar_count<C>(tid);
    if (cnt != 0u)
      mbar_init(sm.bar(tid), cnt);
  }
  // every row of every Q^T buffer zero: the item loads overwrite the valid rows, the padding rows
  // stay zero
  for (int q = 0; q < C::kNQ; ++q) {
    uint8_t *qt = smem + C::kQtOff + uint32_t(q) * C::kQtBytes;
    for (int idx = tid; idx < C::kNCol * 16; idx += kBlock) {
      const int row = idx >> 4, c16 = idx & 15;
      *reinterpret_cast<uint4 *>(qt + qt_off(row, C::kNCol, c16)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < kBCount)
    mbar_fence_init();
  fence_proxy_async_smem();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
