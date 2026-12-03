#pragma once
// Transposed attention item of the multi-request TP7 attention (token item): columns = the 16 + ta
// <= 20 heads of one token (32 with zero rows); tiles = consecutive 8 entries of the token's
// selection list, in list order.
// Per tile of 128 keys (8 blocks of 16 rows):
//   S^T [key 128][col N] = K . Q^T tcgen05.mma kind::f8f6f4 (E4M3, FP32), M128 x N24 x K256 (8 K32
//                                      steps); A = the K panel (K-major, 128-B swizzle), B = Q^T
//                                      (K-major, 128-B swizzle)
//   softmax per column: m = max over the valid keys (selection, causal: key position <= past + j),
//                      mc = RN(m c); p = ex2.approx.ftz.f32 of the FP32 argument RN(RN(S c) - mc)
//                      (+0 for a masked key), P = E4M3 of the FP32 p (cvt.rn.satfinite.e4m3x2.f32);
//                      l = the FP32 sum of the FP32 p (per warp the xreduce32 tree, then ((w0 +
//                      w1) + w2) + w3): the whole-range kernel's p, P and l
//   O^T [dim][col] = V^T . P^T dims 64..191 one M128 MMA, dims 0..63 one M64 MMA (Layout F, lanes
//                                      0..15 of each quarter), 4 K32 steps; A = the panel's value
//                                      columns (MN-major, 128-B swizzle), B = P^T (MN-major, 32-B
//                                      swizzle); O_t = the unnormalized O^T of the tile
// Merge, per column, in tile order: WG1's per-tile finalize merges in the max domain of the tile
//   offsets: M = the largest mc of the column's live tiles, a = ex2.approx.ftz(M - Mn), b =
//   ex2.approx.ftz(mc - Mn) (Mn = max(M, mc); a = 1 if M = Mn, b = 1 if mc = Mn, b = 0 for a dead
//   tile), acc = fma(b, O_t, RN(acc a)), W = RN(RN(W a) + RN(l b)); the item's O =
//   bf16(div.rn(acc, W)), 0 if W = 0 (the whole-range kernel's division; no per-tile 1 / l or
//   log2 l). G = 1 at every N of this segment (one segment per token, ia_tp7m_item_phase.cuh): the
//   merge tree depends on the token's tiles only, never on placement or arrival order. An item
//   without a tile (no selected block) stores one empty segment record (lse = -inf) and merges it
//   (merge_segments: a dead record leaves the state M = -inf, W = 0, so O = 0).
// Relation to the whole-range kernel (csrc/attn): this copy keeps its softmax probabilities and
// their column sums, its exponential instruction and the RN(x - M) form of its arguments, its final
// division and the RMS-norm statistics of the layer input and of the Q / K head rows. Inside the
// GPU every partial sum is FP32, and no accumulation chain is longer than the whole-range kernel's.
// The copy differs only where its Differences line says. Those differences are mathematically equal
// forms, so the whole-range kernel is this copy's reference within them, not a bitwise one.
// Differences: the tiles' unnormalized PV sums are merged in the tile-maximum frame, with no
// per-tile reciprocal or logarithm, where the whole-range kernel normalizes each tile
// (RN(O^T rcp.rn(l))) and merges in the log-sum-exp frame.
// Roles (384 threads): warps 0..3 = WG0 (softmax: lane = key, warp = key quarter); warps 4..7 = WG1
// (merge: lane = dim, warp = dim quarter; the running accumulator lives in registers); warps 8..10
// = the producer group (96 threads: plan, Q^T loads, panel gathers, K8 injection); warp 11 = the
// selection ACK (lane 0, ack_lane), then the MMA issuer (all 32 lanes converged, issuer_loop). A
// warp that executes .sync.aligned tcgen05 instructions never holds a single-thread loop at the
// same time.
//
// Pipelines (phases derived from counts, every waiter at most one phase behind):
//   panel_full[s] / info_free[s]     producer -> issuer, WG0 (tile info, region 0 of the panel) /
//                                    the issuer's TileInfo release (slot_reuse_wait)
//   panel_hi[s]                      producer -> issuer (region 1 of the panel)
//   q_full[q] / q_empty[q]           producer -> issuer / issuer commit after the item's last QK
//   s_full[b]                        issuer commit after QK (s_free[b] is not used: the issuer's
//                                    p_full wait of tile j - kNB covers WG0's S^T reads, qk_l)
//   p_full[b]                        WG0 (P^T) -> issuer, and the producers' TileInfo release
//   stats_full[b]                    WG0 (the column statistics: fin / mc rows, item header) -> WG1
//   o_full[b] / o_free[b] issuer commit after PV (the panel's free barrier) / WG1 after its O^T
//                                    loads
// WG0 writes buffer b of tile j only after o_free of tile j - kNB, so P^T and the column statistics
// are never overwritten under a reader.
// Named barriers: 3 = WG0 (128 threads), 4 = WG1 (128; once per tile after the finalize (WG1 warp
// 4 + kFinWarpQ), and in the item-end epilogues), 5 = producer group (96).
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list;
//              logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    no kPvIn record: the item writes the token's O image directly (oimg_direct /
//              oimg_unit, the same codes as merge_segments; all 20 head slots: the heads past the
//              rank's as zero codes with scale byte 127) and makes the token's one kCntPvIn arrival
//              (relaxed: nothing waits on it); an item without a tile: its empty record at the
//              kPvIn slot pvin_off(tok, 0, h) (FP32 lse at + 384), its kCntPvIn arrival and the
//              merge of that record; either way one release arrival on kCntOImage word tok /
//              kOprojGroupTokens;
//   ACK        every CTA arrives once on the rank's panel barrier once its plans are read
//              (ack_lane: lane 0 of the issuer warp before its issue loop, with the CTA's ticket
//              arrivals); the last of the kGrid arrivals releases ACK = the slot epoch to rank0
//              (system scope).
//   panels     128-B swizzle (TMA map 1, two boxes per block), five panel slots (ring slots 0..3
//              and one in the op scratch), five S^T / P^T / O^T buffers; a slot's panel bytes are
//              released by o_full (the tile's PV commit), its TileInfo by WG0's p_full arrivals and
//              the issuer's info_free arrival (slot_reuse_wait)
//   items      placed statically (item k on CTA k mod kGrid, every item planned up front)
#include "ia_m3_quant.cuh"
#include "ia_tc_common.cuh"
#include "ia_tp7m_oproj_plan.h"
#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

#include "ia_tp7m_planpre.h"

namespace m3ia {
namespace attn {
namespace tp7m {

// the ABI's domain: 16 main + up to kTailMaxHeads = 4 tail heads (MegaArgs::active_heads 0..4)
constexpr int kHeadsMax = 20;  // heads of an attention rank (16 main + up to 4 tail)
constexpr int kTokPerReq = 8;  // tokens of a request
constexpr int kBlockRows = 16; // keys of a block
constexpr int kTileBlocks = 8; // blocks of a tile
constexpr int kTileKeys = kTileBlocks * kBlockRows; // 128
constexpr int kSelMax = 128;                        // selection entries of a token
constexpr int kTokTilesMax = kSelMax / kTileBlocks; // 16
constexpr int kKDim = 256;
constexpr int kVDim = 192;
constexpr int kProdThreads = 96;
constexpr int kBarWg0 = 3, kBarWg1 = 4, kBarProd = 5;

// ---- panel (the 128-B swizzle of K pool map 1): 128 key rows of 256 B in two 128-B column regions
// [128 rows][128 B] (16 KiB each, 1 KiB aligned), chunk c of row R at c ^ (R & 7) (the SWIZZLE_128B
// atom)
constexpr uint32_t kRegionBytes = uint32_t(kTileKeys) * 128u; // 16,384
constexpr uint32_t kPanelBytes = 2u * kRegionBytes;           // 32,768
constexpr int kRegionsPerBlock = 2; // TMA boxes {128 B, 16 rows} per block
__host__ __device__ constexpr uint32_t panel_off(int R, int c16) {
  return uint32_t(c16 >> 3) * kRegionBytes + uint32_t(R) * 128u +
         uint32_t(((c16 & 7) ^ (R & 7)) << 4);
}
// Shared memory descriptor: start, LBO, SBO (bytes), fixed 0b001 at bits 46-48, swizzle mode (2 =
// 128 B, 4 = 64 B, 6 = 32 B).
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo,
                                          uint32_t mode) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo >> 4) & 0x3FFFu) << 16) |
         (uint64_t((sbo >> 4) & 0x3FFFu) << 32) | (uint64_t(1) << 46) | (uint64_t(mode) << 61);
}
// QK A: the panel K-major, 128-B swizzle (SBO = 8 rows x 128 B); K32 step k at region k >> 2, + 32
// B (k & 3).
__device__ __forceinline__ uint64_t desc_k_panel(uint32_t panel_s, int k) {
  return sdesc(panel_s + uint32_t(k >> 2) * kRegionBytes + uint32_t(k & 3) * 32u, 16u, 1024u, 2u);
}
// PV A: the value columns MN-major, 128-B swizzle (SBO = 8 keys x 128 B; one 128-dim atom along M,
// LBO unused); r0 = 1: the M128 MMA over region 1 (K bytes 128..255 = V dims 64..191); r0 = 3: the
// M64 MMA over the upper half of region 0 (K bytes 64..127 = V dims 0..63, start + 64 B inside the
// atom rows); K32 step k (keys 32 k ..) at + 4,096 k.
__device__ __forceinline__ uint64_t desc_v_panel(uint32_t panel_s, int r0, int k) {
  return sdesc(panel_s + (r0 == 1 ? kRegionBytes : 64u) + uint32_t(k) * 4096u, kRegionBytes, 1024u,
               2u);
}
// QK B: Q^T [kblk 2][nrow][128 B] K-major, 128-B swizzle (chunk c of row r at c ^ (r & 7)); K32
// step k at + (k >> 2) nrow 128 + (k & 3) 32.
__device__ __forceinline__ uint64_t desc_q(uint32_t qt_s, int nrow, int k) {
  return sdesc(qt_s + uint32_t(k >> 2) * uint32_t(nrow) * 128u + uint32_t(k & 3) * 32u, 16u, 1024u,
               2u);
}
// PV B: P^T [col block][key 128][32 B] MN-major, 32-B swizzle (chunk c of key row k at c ^ ((k >>
// 2) & 1); LBO = the 4,096-B stride between 32-column blocks, SBO = 8 keys x 32 B); K32 step k at +
// 1,024 k.
__device__ __forceinline__ uint64_t desc_p(uint32_t pt_s, int k) {
  return sdesc(pt_s + uint32_t(k) * 1024u, 4096u, 256u, 6u);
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
// A commit issued by a converged warp (the layer item's issuer warp 11, all 32 lanes, the same
// operand in every lane): elect.sync picks one lane, which issues, so the warp commits once. From a
// single-lane branch ptxas wraps every tcgen05.mma / commit in a per-thread issue loop (ELECT,
// R2UR.BROADCAST, BRA.U.ANY on the issuing thread, the item tile loop's critical role); converged
// and elected, each MMA or commit is one warp-uniform instruction.
__device__ __forceinline__ void tc_commit_w(uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar_s)
      : "memory");
}

// PV's eight MMAs (the two accumulators' K32 steps interleaved, one elect, the o_full commit) with
// the wait for the tile's P^T (an mbarrier phase: wbar / wpar, every lane's try_wait poll, then
// tcgen05.fence::after_thread_sync) inside the same asm block after the elect, so the operands'
// uniform copies need no value the wait produces. The K32 step descriptors are formed inside the
// asm from the step-0 low words: chains d0 (A v1lo + 256 k) and d1 (A v3lo + 256 k), B plo + 64 k
// for both (16-B units: A + 4,096 B, B + 1,024 B per step), so ptxas keeps the descriptors in
// uniform registers (UIADD3) instead of one R2UR.BROADCAST per operand after the wait.
__device__ __forceinline__ void mma8_alt_wait_commit_wo(uint32_t wbar, uint32_t wpar, uint32_t d0,
                                                        uint32_t d1, uint32_t v1lo, uint32_t v3lo,
                                                        uint32_t ahi0, uint32_t ahi1, uint32_t plo,
                                                        uint32_t bhi, uint32_t id0, uint32_t id1,
                                                        uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e, pf, pt, pw;\n\t.reg .b64 da, db;\n\t.reg .b32 t1, t3, tp;\n\t"
      "setp.ne.b32 pf, %0, %0;\n\tsetp.eq.b32 pt, %0, %0;\n\t"
      "elect.sync _|e, 0xffffffff;\n\t"
      "mov.b32 t1, %2;\n\tmov.b32 t3, %3;\n\tmov.b32 tp, %6;\n\t"
      "WAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 pw, [%11], %12;\n\t"
      "@!pw bra WAIT_%=;\n\t"
      "tcgen05.fence::after_thread_sync;\n\t"
      "mov.b64 db, {tp, %7};\n\t"
      "mov.b64 da, {t1, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %8, pf;\n\t"
      "mov.b64 da, {t3, %5};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %9, pf;\n\t"
      "add.u32 t1, t1, 256;\n\tadd.u32 t3, t3, 256;\n\tadd.u32 tp, tp, 64;\n\t"
      "mov.b64 db, {tp, %7};\n\t"
      "mov.b64 da, {t1, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %8, pt;\n\t"
      "mov.b64 da, {t3, %5};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %9, pt;\n\t"
      "add.u32 t1, t1, 256;\n\tadd.u32 t3, t3, 256;\n\tadd.u32 tp, tp, 64;\n\t"
      "mov.b64 db, {tp, %7};\n\t"
      "mov.b64 da, {t1, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %8, pt;\n\t"
      "mov.b64 da, {t3, %5};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %9, pt;\n\t"
      "add.u32 t1, t1, 256;\n\tadd.u32 t3, t3, 256;\n\tadd.u32 tp, tp, 64;\n\t"
      "mov.b64 db, {tp, %7};\n\t"
      "mov.b64 da, {t1, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %8, pt;\n\t"
      "mov.b64 da, {t3, %5};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], da, db, %9, pt;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n\t}" ::"r"(
          d0),
      "r"(d1), "r"(v1lo), "r"(v3lo), "r"(ahi0), "r"(ahi1), "r"(plo), "r"(bhi), "r"(id0), "r"(id1),
      "r"(bar_s), "r"(wbar), "r"(wpar)
      : "memory");
}
// QK's eight K32 steps on one accumulator d and the commit on bar_s from one elect.sync (the
// converged issuer warp; elect.sync with the full membermask picks the same lane every time, PTX
// ISA 9.7.13.14, so ptxas elects and votes once per group instead of once per MMA), the step
// descriptors formed in the asm (steps 0..3: A + 2 k, B + 2 k; steps 4..7: A + kAOff1 + 2 (k - 4),
// B + kBOff1 + 2 (k - 4), 16-B units; the moves are not predicated: a predicated move makes ptxas
// merge the lanes' values with SELs). MMA 0 starts the accumulator (enable-input-d false), every
// other one accumulates; the commit tracks every prior MMA of the elected thread.
template <uint32_t kAOff1, uint32_t kBOff1>
__device__ __forceinline__ void mma8_wo(uint32_t d, uint32_t alo, uint32_t ahi, uint32_t blo,
                                        uint32_t bhi, uint32_t id, uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e, pf, pt;\n\t.reg .b64 da, db;\n\t.reg .b32 ta, tb;\n\t"
      "setp.ne.b32 pf, %0, %0;\n\tsetp.eq.b32 pt, %0, %0;\n\t"
      "elect.sync _|e, 0xffffffff;\n\t"
      "mov.b64 da, {%1, %2};\n\tmov.b64 db, {%3, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pf;\n\t"
      "add.u32 ta, %1, 2;\n\tadd.u32 tb, %3, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, ta, 2;\n\tadd.u32 tb, tb, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, ta, 2;\n\tadd.u32 tb, tb, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, %1, %7;\n\tadd.u32 tb, %3, %8;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, ta, 2;\n\tadd.u32 tb, tb, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, ta, 2;\n\tadd.u32 tb, tb, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "add.u32 ta, ta, 2;\n\tadd.u32 tb, tb, 2;\n\t"
      "mov.b64 da, {ta, %2};\n\tmov.b64 db, {tb, %4};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], da, db, %5, pt;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%6];\n\t}" ::"r"(
          d),
      "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "r"(id), "r"(bar_s), "n"(kAOff1), "n"(kBOff1)
      : "memory");
}
// One 2-D TMA box of the K pool map (x = byte column, y = pool row) into shared memory with an L2
// cache-policy hint, completion on bar (complete_tx).
__device__ __forceinline__ void tma_load_2d_hint(uint32_t dst, const void *tmap, int x, int y,
                                                 uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
               "l"(tmap), "r"(x), "r"(y), "r"(bar), "l"(pol)
               : "memory");
}

// ---- item configuration ----
constexpr int kNBMax = 5; // S^T / P^T / O^T pipeline buffers at most (barrier slots per kind)
// kNCol columns, kNB pipeline buffers, kNQ Q^T buffers, kPanelSlots panels in flight (the four ring
// slots and a fifth one in the op scratch). The template arguments spell the one configuration of
// the layer kernel (CfgTLayer).
template <int kNCol_, int kNB_, bool kSharedSO_, int kNQ_, int kPanelSlots_, bool kUnion_,
          bool kLayer_ = false>
struct ItemCfg {
  static_assert(kNCol_ == 32 && kNB_ == 5 && !kSharedSO_ && kNQ_ == 2 && kPanelSlots_ == 5 &&
                    !kUnion_ && kLayer_,
                "the layer kernel's item configuration: 32 columns, five buffers, panels in the "
                "four ring slots and one op scratch slot");
  static constexpr int kNCol = kNCol_, kNB = kNB_, kNQ = kNQ_, kPanelSlots = kPanelSlots_;
  static constexpr int kChunks = kNCol / 32;
  // tensor memory columns
  static constexpr uint32_t kTmS0 = 0;
  static constexpr uint32_t kTmO1280 = uint32_t(kNB * kNCol);           // O^T dims 0..127, buffer 0
  static constexpr uint32_t kTmO640 = kTmO1280 + uint32_t(kNB * kNCol); // O^T dims 128..191
  // the merge keeps its running accumulator in registers, so no accumulator columns
  static constexpr uint32_t kTmEnd = kTmO640 + uint32_t(kNB * kNCol);
  static_assert(kTmEnd <= kTcTmemCols, "item tensor memory");
  __device__ static __forceinline__ uint32_t tm_s(int b) { return kTmS0 + uint32_t(b * kNCol); }
  __device__ static __forceinline__ uint32_t tm_o128(int b) {
    return kTmO1280 + uint32_t(b * kNCol);
  }
  __device__ static __forceinline__ uint32_t tm_o64(int b) { return kTmO640 + uint32_t(b * kNCol); }
  // op scratch map (offsets from the op scratch base; four of the five panels are in the ring)
  static constexpr uint32_t kQtOff = 0u;
  static constexpr uint32_t kQtBytes = uint32_t(kNCol) * 256u;
  static constexpr uint32_t kPtOff = kQtOff + uint32_t(kNQ) * kQtBytes;
  static constexpr uint32_t kPtBytes = uint32_t(kNCol) * 128u;
  static constexpr uint32_t kRedOff =
      kPtOff + uint32_t(kNB) * kPtBytes;                              // float [max|sum][2][4][32]
  static constexpr uint32_t kHdrOff = kRedOff + 2048u;                // ItemHdr [kNB]
  static constexpr uint32_t kInfoOff = kHdrOff + uint32_t(kNB) * 32u; // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  static constexpr uint32_t kBarOff = kFlagOff + 64u;                           // mbarriers
  static constexpr uint32_t kPlanOff =
      kBarOff + 512u; // 512 B of mbarriers (kNBMax = 5: kBCount = 50 of 64, the five stats_full and
                      // the five panel_hi included)
  // the items' block row addresses (u64) and block ids: one plan buffer per item of the CTA, every
  // item planned before the CTA's first tile
  static constexpr int kPlanBufs = 2;
  static constexpr uint32_t kPlanBufBytes = uint32_t(kSelMax) * 12u;
  static constexpr uint32_t kPlanBytes = uint32_t(kPlanBufs) * kPlanBufBytes;
  static constexpr uint32_t kOBufOff =
      kPlanOff + kPlanBytes; // G = 1: bf16 O [kOBufRows = 19][192] (row 19: kOBufLastOff)
  // rows 0 .. 18 here (19 heads); the row of head 19 (a rank with 4 tail heads) lies at
  // kOBufLastOff, in the alignment gap before the fifth panel slot, so the regions after obuf keep
  // their offsets
  static constexpr int kOBufRows = kHeadsMax - 1;
  static constexpr uint32_t kOBufBytes = uint32_t(kOBufRows * kVDim * 2);
  // the softmax's per-tile column statistics for WG1's finalize, float [kNB][5][kNCol] (rows
  // 0..3: the column sums of WG0 warp w, row 4: the column's m x c), then WG1's coefficient row
  // sets float4 [4][kNCol] (sets 0, 1: the tile parity's coefficients, written by one WG1 warp (4 +
  // kFinWarpQ) for all; sets 2, 3 unused)
  static constexpr uint32_t kFinOff = (kOBufOff + kOBufBytes + 15u) / 16u * 16u;
  static constexpr uint32_t kFinBytes = uint32_t(kNB * 5 * kNCol) * 4u;
  static constexpr uint32_t kCoefWOff = kFinOff + kFinBytes;
  static constexpr uint32_t kCoefWBytes = uint32_t(4 * kNCol) * 16u;
  // TMA panels: per plan buffer and tile of the item the TMA block mask (bits 0..7) and the
  // injection flag (bit 8), uint32 [kPlanBufs][16]
  static constexpr uint32_t kTMetaOff = kCoefWOff + kCoefWBytes;
  static constexpr uint32_t kTMetaBytes = uint32_t(kPlanBufs) * 16u * 4u;
  // panels past the four ring slots (a fifth panel slot in the op scratch, after the item scratch)
  static constexpr int kPanelXSlots = kPanelSlots > 4 ? kPanelSlots - 4 : 0;
  // WG1's coefficient rows split by column parity, float [4 sets][3: inv, a, b][2][16]
  // (column c at [c & 1][c >> 1]): the f32x2 pairs (c, c + 2) of the 16x64b M64 half as 8-B loads;
  // sets 0, 1 by tile parity, as the coefficient rows above
  static constexpr uint32_t kCoefPOff = kTMetaOff + kTMetaBytes;
  static constexpr uint32_t kCoefPBytes = uint32_t(4 * 4 * kNCol) * 4u;
  static constexpr uint32_t kOBufLastOff =
      kCoefPOff + kCoefPBytes; // obuf row kHeadsMax - 1 (16-B aligned)
  static constexpr uint32_t kItemScratchEnd = kOBufLastOff + uint32_t(kVDim * 2);
  // element index of (head row h, dim d) relative to obuf(): rows 0 .. kOBufRows - 1 contiguous,
  // row kOBufRows at kOBufLastOff
  static constexpr int kOBufGap = int(kOBufLastOff - kOBufOff) / 2 - kOBufRows * kVDim;
  __host__ __device__ static constexpr int ob_index(int h, int d) {
    return h * kVDim + d + (h >= kOBufRows ? kOBufGap : 0);
  }
  static constexpr uint32_t kPanelXOff =
      (kItemScratchEnd + 1023u) & ~1023u; // 1 KiB aligned (64-B swizzle phase)
  static constexpr uint32_t kScratchEnd =
      kPanelXSlots > 0 ? kPanelXOff + uint32_t(kPanelXSlots) * kPanelBytes : kItemScratchEnd;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes,
                "item op scratch fits the 92 KiB op scratch");
  static_assert(kOBufLastOff % 16u == 0u && kOBufGap >= 0 &&
                    kOBufLastOff + uint32_t(kVDim * 2) <= kPanelXOff,
                "obuf's last head row: 16-B aligned, after the other rows, inside the gap before "
                "the fifth panel");
};
using CfgTLayer = ItemCfg<32, 5, false, 2, 5, false,
                          true>; // the layer kernel's token item: 5 panel slots, 5 S/P/O buffers

// barrier indices (8 B each at kBarOff)
constexpr int kPanelSlotsMax = 5; // the layer item's 5 panel slots
constexpr int kBPanelFull = 0, kBPanelEmpty = kPanelSlotsMax, kBQFull = 2 * kPanelSlotsMax,
              kBQEmpty = kBQFull + 2, kBSFull = kBQFull + 4, kBSFree = kBSFull + kNBMax,
              kBPFull = kBSFull + 2 * kNBMax, kBOFull = kBSFull + 3 * kNBMax,
              kBOFree = kBSFull + 4 * kNBMax,
              kBPlanDone =
                  kBSFull + 5 * kNBMax, // the producers' plans done (count 96), the ACK lane
    // stats_full(b), count 4 (lane 0 of each WG0 warp): the tile's column
    // statistics (fin rows, mc) and ItemHdr written, WG1's wait before its finalize
    // (p_full(b) follows the P^T stores alone)
    kBStatsFull = kBPlanDone + 1,
              // panel_hi(s), count kProdThreads + tx: the slot's region 1 (key dims
              // 128..255) landed; panel_full(s) tracks region 0 (and the TileInfo, the cp.async
              // rows and the K8 injection of the whole panel): QK's K32 steps 0..3 read region 0
              // only, steps 4..7 region 1 only
    kBPanelHi = kBStatsFull + kNBMax, kBCount = kBPanelHi + kPanelSlotsMax;
static_assert(kBCount * 8 <= 512, "the item barriers fit their 512 B below the plan");
template <class C> __host__ __device__ constexpr int panel_free_bar(int slot) {
  static_assert(C::kNB == C::kPanelSlots, "o_full(slot) is the panel's free barrier");
  return kBOFull + slot;
}

// The barrier whose phase t / kPanelSlots says tile t's MMAs completed (its panel slot t %
// kPanelSlots is free): with as many S^T / P^T / O^T buffers as panel slots (5 and 5) it is
// o_full(t % kNB), committed after PV(t), the tile's last MMAs (the same phase index t / kNB, the
// same parity), so no separate panel_empty commit is issued. o_full's other waiter (WG1) needs no
// change: a phase is observed by every waiter, and neither the producer's reuse wait (tile t +
// kPanelSlots cannot have its PV before its panel) nor WG1's wait (tile t + kNB's PV needs WG1's
// o_free of tile t) can lag a full phase behind. The commit only says the tensor core finished
// reading the panel (the async-proxy reader of the K panel bytes). Why o_full(t) also covers
// QK(t)'s reads of the panel (an ordering the PTX ISA guarantees, not a hardware observation):
// tcgen05.commit makes its mbarrier track the completion of ALL prior asynchronous tcgen05
// operations initiated by the executing thread, not only the last MMA; every QK / PV MMA and commit
// of a CTA's items is issued by one thread, the elected lane of the converged issuer warp 11
// (elect.sync with the full membermask: "the same leader thread is elected for the same membermask
// every time", PTX ISA 9.7.13.14), and QK(t) precedes PV(t) in that thread's program order. The
// same rule makes issuer_drain's last o_full waits cover every MMA of the CTA's tiles
// (oproj_first_pages, ia_tp7m_item_phase.cuh). The explicit consumer release of a slot's TileInfo
// (128 B of generic shared memory, written by the producers, read by generic loads of the issuer
// (flags, qb in qk_l) and of the four WG0 warps (softmax_loop: flags, past, blk, tok, unit, g,
// req)). o_full is the panel's free barrier, so the panel_empty slots carry no commit; slot s's
// panel_empty mbarrier is info_free(s), count kInfoFreeArrivals = 1: the issuer arrives in pv_l(t)
// (after qk_l(t), its only TileInfo read of tile t). The WG0 warps' release is their p_full(t %
// kNB) arrival (lane 0 of each WG0 warp, after the __syncwarp that follows every lane's TileInfo
// reads of the tile; kNB == kPanelSlots, so its buffer is the slot): no extra arrival on the
// softmax warps' per-tile path. A producer thread writes the TileInfo of tile t + kPanelSlots (or
// the end marker) only after it waited phase t / kPanelSlots of p_full(t % kPanelSlots) and of
// info_free(t % kPanelSlots) (mbarrier arrive = release, the wait = acquire, CTA scope), in
// addition to the panel's free barrier (slot_reuse_wait). Its own warps' TileInfo reads
// (signal_oldest) precede their panel_full arrivals, which WG0 and the issuer acquire before their
// arrivals. Parity: phase t / kPanelSlots of either barrier cannot be overtaken (its next phase
// needs reads of tile t + kPanelSlots, which the waiting producer has not written yet) and every
// earlier phase was waited by the slot's previous reuse. Liveness: the arrivals of tile t need
// tiles <= t + 1 only (WG0: S^T(t); the issuer: panel_full(t + 1), its lookahead), which the
// producer wrote before it waits; p_full(t) also precedes PV(t), i.e. o_full(t), which the producer
// waits first.
constexpr int kBInfoFree = kBPanelEmpty;
constexpr uint32_t kInfoFreeArrivals =
    1u; // the issuer; the WG0 warps release through their p_full arrivals

struct TileInfo { // 128 B, written by the producers (after slot_reuse_wait) before their arrivals
                  // on panel_full
  int past;       // the request's past
  int tok;        // token within the request (0..7)
  int flags;      // bit 0 first tile of the item, bit 1 last tile, bit 2 end of the CTA's work
  int unit;       // token index
  int g;          // segment
  int qb;         // Q^T buffer
  int req;        // request index
  int pad;
  int blk[kTileBlocks]; // logical block ids (-1: padding)
  int pad2[16];
};
static_assert(sizeof(TileInfo) == 128, "tile info");
struct ItemHdr { // 32 B, WG0 -> WG1 per buffer
  int flags, unit, g, req, tok, pad[3];
};
constexpr int kFirst = 1, kLast = 2, kEnd = 4;
// the tile's 128 keys all lie below the request's past (every block whole by TMA, no K8
// injection, no padding block): every key is valid for every token of the request, so WG0 skips the
// key masking (softmax_loop)
constexpr int kFullKeys = 8;

// ---- inputs and outputs (ia_tp7m_item_phase.cuh item_args) ----
struct ItemArgs {
  int n_tokens, n_req, heads, G;
  uint32_t use;    // call count of these counters (targets = arrivals per call x use)
  float c;         // RN(scale log2 e)
  const int *past; // [B]
  const int *btab; // [B][bt_pitch] physical page per 32 blocks
  int bt_pitch;
  const uint8_t *kpool;      // [pages][32 blocks][16 rows][256 B]
  const uint8_t *zero16;     // 16 readable bytes (address operand of zero-filled copies)
  uint32_t *seg_cnt;         // [N]: the kCntPvIn word of each token
  uint32_t *ticket;          // the item ticket line (the CTA's ticket arrivals, ack_lane)
  // ---- the layer's records (see the file header) ----
  const int *req_id;         // [B] block-table row of request slot b (null: b)
  const uint8_t *arena_main; // main IA arena: selection, Q8 (main heads), K8 records
  const uint8_t *arena_tail; // tail IA arena: Q8 records of the tail heads
  uint8_t *pv_main;          // main IA arena: segment records of the main heads, the O image
  uint8_t *pv_tail;          // tail IA arena: segment records of the tail heads
  uint32_t *oimg_cnt;        // kCntOImage words of the main arena's counter set B
  uint32_t *panel_barrier;   // the rank's panel barrier word of the slot
  uint32_t *selection_ack; // rank0's ACK word of this rank (null: none)
  uint32_t epoch, tail_epoch; // the slot epochs of the main / tail arena
  int head_base;              // 16 rank: the rank's first global head
  const void *k_tmap;         // the K pool's tensor map 1 (128-B swizzle, box {128 B, 16 rows}: two
                              // boxes per block); null: cp.async only
};

// ---- shared memory views ----
template <class C> struct Smem {
  uint8_t *base; // op scratch
  uint8_t *ring; // ring: panels 0..3
  __device__ uint32_t panel_s(int slot) const {
    if constexpr (C::kPanelXSlots > 0) { // the fifth panel slot in the op scratch
      if (slot >= 4)
        return smem_u32(base + C::kPanelXOff) + uint32_t(slot - 4) * kPanelBytes;
    }
    return smem_u32(ring) + uint32_t(slot) * kRingSlotBytes;
  }
  __device__ uint32_t qt_s(int q) const {
    return smem_u32(base + C::kQtOff) + uint32_t(q) * C::kQtBytes;
  }
  __device__ uint32_t pt_s(int b) const {
    return smem_u32(base + C::kPtOff) + uint32_t(b) * C::kPtBytes;
  }
  __device__ float *red(int kind, int buf) const {
    return reinterpret_cast<float *>(base + C::kRedOff) + (kind * 2 + buf) * 128;
  }
  __device__ ItemHdr *hdr(int b) const {
    return reinterpret_cast<ItemHdr *>(base + C::kHdrOff) + b;
  }
  __device__ TileInfo *info(int slot) const {
    return reinterpret_cast<TileInfo *>(base + C::kInfoOff) + slot;
  }
  __device__ int *flags() const { return reinterpret_cast<int *>(base + C::kFlagOff); }
  __device__ uint32_t bar(int i) const { return smem_u32(base + C::kBarOff) + 8u * uint32_t(i); }
  __device__ const uint8_t **ent_addr(int pb = 0) const {
    return reinterpret_cast<const uint8_t **>(base + C::kPlanOff + uint32_t(pb) * C::kPlanBufBytes);
  }
  __device__ int *ent_blk(int pb = 0) const {
    return reinterpret_cast<int *>(base + C::kPlanOff + uint32_t(pb) * C::kPlanBufBytes +
                                   uint32_t(kSelMax) * 8u);
  }
  __device__ uint16_t *obuf() const { return reinterpret_cast<uint16_t *>(base + C::kOBufOff); }
  __device__ float *fin(int b) const {
    return reinterpret_cast<float *>(base + C::kFinOff) + b * 5 * C::kNCol;
  }
  __device__ float4 *coefw(int q) const {
    return reinterpret_cast<float4 *>(base + C::kCoefWOff) + q * C::kNCol;
  }
  __device__ float *coefp(int q) const {
    return reinterpret_cast<float *>(base + C::kCoefPOff) + q * 4 * C::kNCol;
  }
  __device__ uint32_t *tmeta(int pb) const {
    return reinterpret_cast<uint32_t *>(base + C::kTMetaOff) + pb * 16;
  }
};

// A producer thread's wait before it rewrites panel slot `slot` for tile j >= kPanelSlots (its
// TileInfo, its K panel bytes), slot_reuse_wait: the slot's free barrier (the tensor core read the
// panel of tile j - kPanelSlots: o_full), p_full(slot) and info_free(slot) (every generic reader of
// that tile's TileInfo released it); the same phase index (j / kPanelSlots) - 1 for all.
// slot_info_wait is the TileInfo half alone (the whole-TMA tile path waits the panel's free barrier
// first, issues its boxes, then this before its TileInfo stores).
template <class C>
__device__ __forceinline__ void slot_info_wait(const Smem<C> &sm, int slot, uint32_t j) {
  const uint32_t par = ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u;
  mbar_wait(sm.bar(kBPFull + slot), par);
  mbar_wait(sm.bar(kBInfoFree + slot), par); // the issuer's release
}
template <class C>
__device__ __forceinline__ void slot_reuse_wait(const Smem<C> &sm, int slot, uint32_t j) {
  const uint32_t par = ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u;
  mbar_wait(sm.bar(panel_free_bar<C>(slot)), par);
  // WG0's release of the slot's TileInfo: its p_full(slot) arrivals (lane 0 of each WG0 warp after
  // the __syncwarp that follows every lane's TileInfo reads of the tile; kNB == kPanelSlots, so
  // buffer == slot), already made for the issuer, instead of four extra info_free arrivals on the
  // softmax warps' per-tile path; the same phase index (p_full(slot) completed phase j /
  // kPanelSlots - 1 before PV(j - kPanelSlots), i.e. before o_full above)
  mbar_wait(sm.bar(kBPFull + slot), par);
  mbar_wait(sm.bar(kBInfoFree + slot), par); // the issuer's release
}

// ---- the merge of one (column, record) into the state, the merged value ----
struct MergeCoef {
  float a, b;
};
__device__ __forceinline__ MergeCoef merge_step(float &M, float &W, float lse) {
  if (lse == -INFINITY)
    return MergeCoef{1.f, 0.f};
  if (M == -INFINITY) {
    M = lse;
    W = 1.f;
    return MergeCoef{0.f, 1.f};
  }
  const float Mn = fmaxf(M, lse);
  const float a = M == Mn ? 1.f : tc_exp2(__fsub_rn(M, Mn));
  const float b = lse == Mn ? 1.f : tc_exp2(__fsub_rn(lse, Mn));
  W = __fadd_rn(__fmul_rn(W, a), b);
  M = Mn;
  return MergeCoef{a, b};
}
__device__ __forceinline__ float merged_value(float acc, float W) {
  return W > 0.f ? __fdiv_rn(acc, W) : 0.f;
}

// Column = head; a column is valid for the token's heads.
template <class C> __device__ __forceinline__ bool col_valid(int col, int heads) {
  return col < heads;
}

// Segment record g of (token, column) at the kPvIn slot pvin_off(tok, g, h) of the head's arena:
// bf16 O [192] at + 0, its FP32 lse at + 384. This copy stores only the empty record of an item
// without a tile (g = 0, lse = -inf; its O words are neither written nor read, merge_segments).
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
// One warp, 32 dims (dims 32 dd + lane) of (token, head): the O image codes of the group and
// its scale byte from the bf16 values v (the MX exponent of the group's bf16 amax; E4M3 of v 2^-e,
// satfinite; zero when e = -127).
__device__ __forceinline__ void oimg_store_group(uint8_t *arena, int tok, int h, int dd, uint16_t v,
                                                 int lane) {
  uint32_t amax = uint32_t(v) & 0x7fffu;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t other = __shfl_xor_sync(0xffffffffu, amax, o);
    amax = amax > other ? amax : other;
  }
  const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
  const uint32_t code =
      e4m3_from_f32(__fmul_rn(bf16_bits_to_f32(v), mx_scale_mul(e))) & qmx_payload_mask(e) & 0xffu;
  arena[::m3ia::tp7m::region::oimg_code_off(tok, h, 32 * dd + lane)] = uint8_t(code);
  if (lane == 0)
    arena[::m3ia::tp7m::region::oimg_sf_off(tok, h, 32 * dd)] = uint8_t(mx_scale_byte(e));
}
// The merge of the G segment records of a unit into its output, by a group of nwarps warps (warp
// index gw, lane; named barrier bar of bar_threads threads): one column per warp at a time, lanes
// over the 192 dims; records read at L2 (after the caller's acquire of the unit's counter). Its
// only caller is an item without a tile (G = 1: the unit's one record, empty, lse = -inf), so
// merge_step gives b = 0, no O word is read and every valid column is merged_value(+0, 0) = +0.
// The output is the token's O image (the head slots past the rank's heads included), then the
// group's barrier and one release arrival on kCntOImage.
template <class C>
__device__ void merge_segments(const ItemArgs &a, int unit, int gw, int nwarps, int lane, int bar,
                               int bar_threads) {
  for (int col = gw; col < C::kNCol; col += nwarps) {
    if (!col_valid<C>(col, a.heads)) {
      if (col < ::m3ia::tp7m::region::kOImgHeads) { // a head slot the rank does not have: zero
                                                    // codes, scale byte 127
#pragma unroll
        for (int dd = 0; dd < 6; ++dd) {
          a.pv_main[::m3ia::tp7m::region::oimg_code_off(unit, col, 32 * dd + lane)] = 0u;
          if (lane == 0)
            a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, col, 32 * dd)] =
                uint8_t(mx_scale_byte(0));
        }
      }
      continue;
    }
    const int tok = unit, h = col;
    float M = -INFINITY, W = 0.f, acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < a.G; ++g) {
      const float lse_g = __ldcg(seg_lse_at<C>(a, unit, g, col));
      const MergeCoef mc = merge_step(M, W, lse_g);
      if (mc.b == 0.f)
        continue;
      const uint16_t *so = seg_o_at<C>(a, unit, g, col);
#pragma unroll
      for (int dd = 0; dd < 6; ++dd) {
        const float og = bf16_bits_to_f32(__ldcg(so + lane + 32 * dd));
        acc[dd] = fmaf(mc.b, og, __fmul_rn(acc[dd], mc.a));
      }
    }
#pragma unroll
    for (int dd = 0; dd < 6; ++dd)
      oimg_store_group(a.pv_main, tok, h, dd, f32_to_bf16_bits(merged_value(acc[dd], W)), lane);
  }
  // every thread of the group stored its part of the token's image; each writer fences its generic
  // image stores to the async proxy (the OPROJ units read the image by bulk copies) before the
  // barrier and release
  asm volatile("fence.proxy.async.global;" ::: "memory");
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

// =====================================================================================================================
// Producer group (warps 8..10, pt = 0..95): takes the CTA's items, plans their tiles, loads Q^T,
// gathers the panels.
// =====================================================================================================================
struct PendingGroup { // one committed cp.async group not yet signaled: a Q^T buffer or a tile
  int kind;           // 1 Q^T, 2 tile
  uint32_t idx;       // Q^T buffer / tile index
  int slot, inject, req, past;
};
template <class C> struct ProducerState {
  uint32_t tile;   // tiles issued by this CTA
  uint32_t qitem;  // Q^T loads issued
  int npend, head; // pending groups (oldest at head), at most 4
  PendingGroup pend[4];
};

// The oldest pending group is complete (every producer thread waited for it): inject the K8 rows of
// a tile, fence the generic writes to the async proxy, arrive.
template <class C>
__device__ __forceinline__ void signal_oldest(const ItemArgs &a, const Smem<C> &sm,
                                              ProducerState<C> &ps, int pt) {
  const PendingGroup g = ps.pend[ps.head];
  if (g.kind == 2 && g.inject) {
    named_sync(
        kBarProd,
        kProdThreads); // every thread's copies of the tile completed (zero fill of the step's rows)
    const TileInfo &ti = *sm.info(g.slot);
    const uint32_t panel = sm.panel_s(g.slot);
    for (int idx = pt; idx < kTokPerReq * 16; idx += kProdThreads) {
      const int r8 = idx >> 4, c16 = idx & 15, pos = g.past + r8, blk = pos >> 4;
      int e = -1;
#pragma unroll
      for (int q = 0; q < kTileBlocks; ++q)
        if (ti.blk[q] == blk)
          e = q;
      if (e >= 0) { // the two K8 records of the chunk (dims 16 c16 .. + 15), tag = the slot epoch
        const int tok = g.req * kTokPerReq + r8;
        // the chunk's two K8 records polled together (both loads in flight per pass), each
        // validated by its own tag
        const uint8_t *rec0 = a.arena_main + arena::k8_rec_off(tok, 2 * c16);
        const uint8_t *rec1 = a.arena_main + arena::k8_rec_off(tok, 2 * c16 + 1);
        uint64_t lo0, hi0, lo1, hi1;
        ld_rec_gpu(rec0, lo0, hi0);
        ld_rec_gpu(rec1, lo1, hi1);
        bool p0 = uint32_t(hi0 >> 32) != a.epoch, p1 = uint32_t(hi1 >> 32) != a.epoch;
        while (p0 || p1) {
          if (p0)
            ld_rec_gpu(rec0, lo0, hi0);
          if (p1)
            ld_rec_gpu(rec1, lo1, hi1);
          p0 = p0 && uint32_t(hi0 >> 32) != a.epoch;
          p1 = p1 && uint32_t(hi1 >> 32) != a.epoch;
        }
        sts_64(panel + panel_off(e * kBlockRows + (pos & 15), c16),
               make_uint2(uint32_t(lo0), uint32_t(lo0 >> 32)));
        sts_64(panel + panel_off(e * kBlockRows + (pos & 15), c16) + 8u,
               make_uint2(uint32_t(lo1), uint32_t(lo1 >> 32)));
      }
    }
  }
  fence_proxy_async_smem();
  mbar_arrive(sm.bar(g.kind == 1 ? kBQFull + int(g.idx) : kBPanelFull + g.slot));
  if (g.kind == 2) // region 1's readiness: the same thread's fenced writes of the tile
    mbar_arrive(sm.bar(kBPanelHi + g.slot));
  ps.head = (ps.head + 1) & 3;
  --ps.npend;
}
__device__ __forceinline__ void cp_async_wait_n(int n) {
  if (n <= 0)
    cp_async_wait_0();
  else if (n == 1)
    cp_async_wait_1();
  else if (n == 2)
    asm volatile("cp.async.wait_group 2;" ::: "memory");
  else
    asm volatile("cp.async.wait_group 3;" ::: "memory");
}
// A group was just committed: push it, keep at most `keep` groups unsignaled (0: signal it at
// once), signal the older ones in commit order.
template <class C>
__device__ __forceinline__ void push_group(const ItemArgs &a, const Smem<C> &sm,
                                           ProducerState<C> &ps, const PendingGroup &g, int keep,
                                           int pt) {
  ps.pend[(ps.head + ps.npend) & 3] = g;
  ++ps.npend;
  if (ps.npend > keep) {
    cp_async_wait_n(keep);
    while (ps.npend > keep)
      signal_oldest(a, sm, ps, pt);
  }
}
template <class C>
__device__ __forceinline__ void flush_pending(const ItemArgs &a, const Smem<C> &sm,
                                              ProducerState<C> &ps, int pt) {
  if (ps.npend == 0)
    return;
  cp_async_wait_0();
  while (ps.npend > 0)
    signal_oldest(a, sm, ps, pt);
}

// The plans of the CTA's np <= kPlanBufs items at once (plan buffer i = item i; tok / req per
// item): the selection of each item's token (request req) into its plan (block ids and block row
// addresses of the token's tiles, padded to whole tiles with -1 / zero16). Producer warp i polls
// item i's kSelRecPerTok records (lane l: record l, polled until its tag is the slot epoch), so the
// record waits of the items overlap; header words of plan 0 at flags 12..14, of plan 1 at flags
// 4..6; then every producer thread decodes each plan (the entries in record order, owner-major:
// logical block id = sel_block(owner, slot)). Ends with a producer barrier.
template <class C>
__device__ void plan_selections(const ItemArgs &a, const Smem<C> &sm, int np,
                                const int (&tok)[C::kPlanBufs], const int (&req)[C::kPlanBufs],
                                int pt, int (&count)[C::kPlanBufs]) {
  static_assert(
      C::kPlanBufs <= 2 && arena::kSelRecPerTok <= 32 && C::kPlanBufs * 32 <= kProdThreads &&
          arena::kSelRecSlots == 6 && 6 * (arena::kSelRecPerTok - 1) >= kSelMax,
      "one producer warp per plan polls its records; the entry records cover the 128 entries");
  int *fl = sm.flags();
  const int ip = pt >> 5, ln = pt & 31;
  // each item's block-table row (the request's req_id: a call input) loaded once, before the record
  // polls, so its round trip overlaps theirs
  int brow[C::kPlanBufs];
#pragma unroll
  for (int i = 0; i < C::kPlanBufs; ++i)
    brow[i] = i < np ? (a.req_id != nullptr ? a.req_id[req[i]] : req[i]) : 0;
  if (ip < np && ln < arena::kSelRecPerTok) {
    int *eb = sm.ent_blk(ip);
    int *hw = fl + (ip == 0 ? 12 : 4);
    const uint8_t *p =
        a.arena_main + arena::selrec_off(ip == 0 ? tok[0] : tok[C::kPlanBufs - 1], ln);
    uint64_t lo, hi;
    ld_rec(p, lo, hi);
    while (uint32_t(hi >> 32) != a.epoch) {
      __nanosleep(32);
      ld_rec(p, lo, hi);
    }
    const uint32_t w[3] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi)};
    if (ln == 0) {
      hw[0] = int(w[0]);
      hw[1] = int(w[1]);
      hw[2] = int(w[2]);
    } else {
#pragma unroll
      for (int q = 0; q < arena::kSelRecSlots; ++q) {
        const int e = arena::kSelRecSlots * (ln - 1) + q;
        if (e < kSelMax)
          eb[e] = int((w[q >> 1] >> (16 * (q & 1))) &
                      0xffffu); // the entry's slot (logical block id / 8)
      }
    }
  }
  named_sync(kBarProd, kProdThreads);
  // the decode of both plans in three steps, so the thread's block-table loads of every entry of
  // every item are in flight at once (one dependent round trip for the whole plan): (1) the block
  // ids of the thread's entries e = pt + kProdThreads q of each item (registers; the same owner-run
  // decode), (2) the page loads, (3) the stores of eb / ea. A thread reads and writes only its own
  // entries, so the steps need no barrier between them; the values are those of an entry-by-entry
  // decode (bitwise the same plans).
  constexpr int kPer = (kSelMax + kProdThreads - 1) / kProdThreads;
  static_assert(kPer * kProdThreads >= kSelMax && kPer <= 2,
                "at most two entries per producer thread and plan");
  int blkv[C::kPlanBufs][kPer], pagev[C::kPlanBufs][kPer];
#pragma unroll
  for (int i = 0; i < C::kPlanBufs; ++i) {
    count[i] = 0;
    const int *hw = fl + (i == 0 ? 12 : 4);
    const uint32_t w0 = i < np ? uint32_t(hw[0]) : 0u, w1 = i < np ? uint32_t(hw[1]) : 0u;
    const int cnt = i < np ? min(arena::sel_count(uint32_t(hw[2])), kSelMax) : 0;
    count[i] = cnt;
    const int *eb = sm.ent_blk(i);
#pragma unroll
    for (int q = 0; q < kPer; ++q) {
      const int e = pt + kProdThreads * q;
      int blk = -1;
      if (e < cnt) { // the owner of entry e: the run of the owner counts that holds it
        int owner = 0, first = 0;
#pragma unroll 1
        for (; owner < kWorld - 1; ++owner) {
          const int n = arena::sel_owner_count(w0, w1, owner);
          if (e < first + n)
            break;
          first += n;
        }
        blk = arena::sel_block(owner, eb[e]);
      }
      blkv[i][q] = blk;
    }
  }
#pragma unroll
  for (int i = 0; i < C::kPlanBufs; ++i)
#pragma unroll
    for (int q = 0; q < kPer; ++q)
      pagev[i][q] = blkv[i][q] >= 0 ? a.btab[size_t(brow[i]) * a.bt_pitch + (blkv[i][q] >> 5)] : 0;
#pragma unroll
  for (int i = 0; i < C::kPlanBufs; ++i) {
    if (i < np) {
      int *eb = sm.ent_blk(i);
      const uint8_t **ea = sm.ent_addr(i);
      const int padded = (count[i] + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
#pragma unroll
      for (int q = 0; q < kPer; ++q) {
        const int e = pt + kProdThreads * q;
        if (e < padded) {
          const int blk = blkv[i][q];
          eb[e] = blk;
          // the block's address: kpool + (page 32 + blk % 32) 16 rows x 256 B
          ea[e] = blk >= 0
                      ? a.kpool + (size_t(pagev[i][q]) * 32 + size_t(blk & 31)) * kBlockRows * kKDim
                      : a.zero16;
        }
      }
    }
  }
  named_sync(kBarProd, kProdThreads);
}

// The early plan of the CTA's item r by producer warp r (warps 8 / 9 of the CTA, lane =
// lane), made at the end of the warp's PROJ role, before the PROJ -> ITEM boundary (registers and
// global loads only: the op scratch still belongs to PROJ); in the big pass also by producer warp
// 11 for items 0 and 1 (r argument), repeated by item_plan_early_big (ia_tp7m_item_phase.cuh) until
// made or until the pass's last MMA was issued. ONE non-blocking read of the item's kSelRecPerTok
// selection records (lane l: record l, the same self-validating 16-B records plan_selections polls,
// tag = the call's main epoch: a record of an earlier call never matches); when every record
// carries the tag, the decode of the item's 128 entries (lane l: entries l + 32 q, the owner-run
// decode of plan_selections, each entry's 16-bit slot by shuffle from its record's lane, the header
// words from lane 0) and their block-table pages (four loads in flight); else p.count = -1 and
// producer_loop makes the plan after the boundary (plan_selections). It never waits, so a
// late selection cannot hold the boundary (which the consumers' QKFIN start follows) back. The same
// values as plan_selections (bitwise the same plans).
template <class C>
__device__ void plan_early(const ItemArgs &a, int cta, int grid, int r, int lane,
                           tp7m_plan::PlanPre &p) {
  static_assert(
      tp7m_plan::kPerLane * 32 >= kSelMax && arena::kSelRecSlots == 6 &&
          1 + (kSelMax - 1) / arena::kSelRecSlots < arena::kSelRecPerTok &&
          arena::kSelRecPerTok <= 32,
      "the early plan: four entries per lane, the slot records of every entry in the warp's lanes");
  p.count = -1;
  const int n_items = a.n_tokens * a.G;
  const int nk = cta < n_items ? (n_items - 1 - cta) / grid + 1 : 0;
  if (r >= nk || r >= C::kPlanBufs)
    return;
  const int tok = (cta + grid * r) / a.G, req = tok / kTokPerReq;
  const int brow = a.req_id != nullptr ? a.req_id[req] : req;
  uint64_t lo = 0u, hi = 0u;
  bool ok = true;
  if (lane < arena::kSelRecPerTok) {
    ld_rec(a.arena_main + arena::selrec_off(tok, lane), lo, hi);
    ok = uint32_t(hi >> 32) == a.epoch;
  }
  if (!__all_sync(0xffffffffu, ok))
    return;
  const int past = a.past[req];
  const uint32_t l0 = uint32_t(lo), l1 = uint32_t(lo >> 32), h0 = uint32_t(hi);
  const uint32_t w0 = __shfl_sync(0xffffffffu, l0, 0), w1 = __shfl_sync(0xffffffffu, l1, 0),
                 w2 = __shfl_sync(0xffffffffu, h0, 0);
  const int cnt = min(arena::sel_count(w2), kSelMax);
  int blk[tp7m_plan::kPerLane];
#pragma unroll
  for (int q = 0; q < tp7m_plan::kPerLane; ++q) {
    const int e = lane + 32 * q, src = 1 + e / arena::kSelRecSlots, qs = e % arena::kSelRecSlots;
    const uint32_t s0 = __shfl_sync(0xffffffffu, l0, src), s1 = __shfl_sync(0xffffffffu, l1, src),
                   s2 = __shfl_sync(0xffffffffu, h0, src);
    const uint32_t wv = (qs >> 1) == 0 ? s0 : ((qs >> 1) == 1 ? s1 : s2);
    blk[q] = -1;
    if (e < cnt) { // the owner of entry e: the run of the owner counts that holds it
      int owner = 0, first = 0;
#pragma unroll 1
      for (; owner < kWorld - 1; ++owner) {
        const int n = arena::sel_owner_count(w0, w1, owner);
        if (e < first + n)
          break;
        first += n;
      }
      blk[q] = arena::sel_block(owner, int((wv >> (16 * (qs & 1))) & 0xffffu));
    }
  }
#pragma unroll
  for (int q = 0; q < tp7m_plan::kPerLane; ++q) {
    p.blk[q] = blk[q];
    p.page[q] = blk[q] >= 0 ? a.btab[size_t(brow) * a.bt_pitch + (blk[q] >> 5)] : 0;
  }
  p.past = past;
  p.count = cnt;
}

// Lane 0 of the issuer warp before its converged issue loop: once every producer thread
// arrived on kBPlanDone after its plans (every selection read of the CTA: mbarrier arrive =
// release, the wait = acquire, CTA scope), the selection ACK arrival (the last of the kGrid
// arrivals releases the records to rank0: fence.acq_rel.gpu, st.release.sys) and the CTA's ticket
// arrivals (max(nk, 1): its claims; nothing waits on the line). The producers do not wait for these
// round trips (their tiles and Q^T loads follow their plans at once).
template <class C>
__device__ void ack_lane(const ItemArgs &a, const Smem<C> &sm, int cta, int grid) {
  const int n_items = a.n_tokens * a.G;
  const int nk = cta < n_items ? (n_items - 1 - cta) / grid + 1 : 0;
  mbar_wait(sm.bar(kBPlanDone), 0u);
  __threadfence();
  const uint32_t before = atomicAdd(a.panel_barrier, 1u);
  if (panel_barrier_last(before, a.epoch) && a.selection_ack != nullptr) {
    fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(a.selection_ack), "r"(a.epoch)
                 : "memory");
  }
  atomicAdd(a.ticket, uint32_t(nk > 1 ? nk : 1));
}

// the first item's leading whole-TMA tiles issued before its Q^T polls: at most kEarlyTilesMax
// (below kPanelSlots), so fewer K panel loads compete with the QKFIN partial loads of the call;
// three K panels of the CTA's first item are in flight while its producers wait for the item's Q8
// records, and the first item starts from three landed panels
constexpr int kEarlyTilesMax = 3;
// the tile of the CTA's first item at whose start the producers load the second item's Q^T: 8.
// Scheduling only: the same Q^T values and waits (q_full / q_empty, the Q8 record polls) at an
// earlier program point of the producers' tile loop
constexpr int kQtPreTile = 8;
template <class C, bool kPre = false>
__device__ void producer_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int grid, int pt,
                              const tp7m_plan::PlanPre *pre = nullptr, bool prefill = false) {
  ProducerState<C> ps{};
  int *fl = sm.flags();
  // Groups kept unsignaled after a commit (tile j is signaled once tile j + keep is committed;
  // kItemGatherDepth = keep + 1 groups in flight). Committing tile t waits for the PV of tile t - S
  // (S panel slots). The issuer needs tile j + 1 signaled before PV(j) (its lookahead), so keep <=
  // S - 2 excludes the cycle.
  constexpr int keep_cp = tp7m_policy::kItemGatherDepth - 1;
  static_assert(keep_cp >= 0 && keep_cp <= C::kPanelSlots - 2,
                "gather depth: 1 .. panel slots - 1");
  // TMA panels (valid map): the history blocks arrive by TMA on panel_full (complete_tx), so a tile
  // is signaled right after its commit; only the cp.async chunks of the partial and padding blocks
  // are waited.
  const bool tma = a.k_tmap != nullptr;
  const int keep = tma ? 0 : keep_cp;
  if (tma) // every producer warp may issue TMA loads (a whole-TMA tile goes to warp j % 3)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  const int n_items = a.n_tokens * a.G;
  // The CTA's items are k = cta + grid r (r < nk), placed statically and planned up front (every
  // selection read of the CTA before its first tile); then the CTA's ticket add, max(nk, 1) = the
  // claims of this CTA (its successful claims and its failed one: the call adds max(N G, kGrid)),
  // and its selection ACK arrival, so rank0 gets the ACK once the plans are read instead of after
  // the CTA's last tile.
  const int nk = cta < n_items ? (n_items - 1 - cta) / grid + 1 : 0;
  int r_item = 0;
  int nsel_r[C::kPlanBufs];
  int past_r[C::kPlanBufs]; // each planned item's request past, loaded with the plan
  int tok_r[C::kPlanBufs], req_r[C::kPlanBufs];
#pragma unroll
  for (int r = 0; r < C::kPlanBufs; ++r) {
    const int ur = (cta + grid * r) / a.G;
    tok_r[r] = ur;
    req_r[r] = ur / kTokPerReq;
    past_r[r] = 0;
  }
  const int np = nk < C::kPlanBufs ? nk : C::kPlanBufs;
  // the wide calls' early plans (producer warp r made item r's at the end of the wide PROJ pass:
  // plan_early, pre = this thread's; nullptr outside the wide calls: the big pass's early plans
  // take the prefill path below, which skips plan_selections when every item's plan was made, and
  // plan_selections runs otherwise): each warp r < np publishes its count (-1: not made) and past
  // at flags 8 + r / 10 + r; when every item's plan was made, warp r stores item r's entries into
  // plan buffer r (its own entries only: e = lane + 32 q < padded, the values plan_selections
  // stores) and every producer thread takes the counts and pasts from the flags; else (a
  // selection not yet published at the end of PROJ) the plans are made here (plan_selections).
  // Two producer barriers order the flag writes before their reads and the plan stores before
  // every later read of the plan buffers (as plan_selections' last barrier). flags 8..11 have no
  // other user.
  bool pre_ok = false;
  if (kPre && pre != nullptr) {
    const int ipw = pt >> 5, lnw = pt & 31;
    if (ipw < np && lnw == 0) {
      fl[8 + ipw] = pre->count;
      fl[10 + ipw] = pre->past;
    }
    named_sync(kBarProd, kProdThreads);
    pre_ok = np > 0;
#pragma unroll
    for (int r = 0; r < C::kPlanBufs; ++r)
      if (r < np && fl[8 + r] < 0)
        pre_ok = false;
    if (pre_ok) {
      // every selection read of the CTA was the early plan's (before the PROJ -> ITEM CTA
      // barrier, proj_end's): the plan done arrival (the ACK lane's wait) at once, ahead of the
      // plan buffer copies below (nothing else waits on it)
      mbar_arrive(sm.bar(kBPlanDone));
      if (ipw < np) {
        int *eb = sm.ent_blk(ipw);
        const uint8_t **ea = sm.ent_addr(ipw);
        const int padded = (pre->count + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
#pragma unroll
        for (int q = 0; q < tp7m_plan::kPerLane; ++q) {
          const int e = lnw + 32 * q;
          if (e < padded) {
            const int blk = pre->blk[q];
            eb[e] = blk;
            // the block's address: kpool + (page 32 + blk % 32) 16 rows x 256 B
            ea[e] = blk >= 0 ? a.kpool + (size_t(pre->page[q]) * 32 + size_t(blk & 31)) *
                                             kBlockRows * kKDim
                             : a.zero16;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < C::kPlanBufs; ++r) {
        nsel_r[r] = r < np ? fl[8 + r] : 0;
        past_r[r] = r < np ? fl[10 + r] : 0;
      }
      named_sync(kBarProd, kProdThreads);
    }
  } else if (prefill) {
    // the big PROJ pass's early plans (ia_tp7m_item_phase.cuh item_plan_early_big): already in
    // plan buffers 0 / 1 with their counts / pasts at flags 8 + r / 10 + r (-1: not made), stored
    // before the producers' setup barrier (phase_qkfin_item), so every producer thread reads them
    // here; when every item's plan was made, the plan path below is skipped (the same plans,
    // bitwise)
    pre_ok = np > 0;
#pragma unroll
    for (int r = 0; r < C::kPlanBufs; ++r)
      if (r < np && fl[8 + r] < 0)
        pre_ok = false;
    if (pre_ok) {
#pragma unroll
      for (int r = 0; r < C::kPlanBufs; ++r) {
        nsel_r[r] = r < np ? fl[8 + r] : 0;
        past_r[r] = r < np ? fl[10 + r] : 0;
      }
    }
  }
  if (!pre_ok) {
    // the item's request past (a call input) issued before the plan's record polls, so the item's
    // tile masks do not wait for a past load after the plan (one dependent round trip less ahead
    // of the item's first tiles)
#pragma unroll
    for (int r = 0; r < C::kPlanBufs; ++r)
      past_r[r] = r < nk ? a.past[req_r[r]] : 0;
    plan_selections<C>(a, sm, np, tok_r, req_r, pt, nsel_r);
  }
  // the selection ACK and the ticket arrivals are made by lane 0 of the issuer warp (ack_lane)
  // once every producer thread arrived here (all selection reads of the CTA done: plan_selections
  // ends with a producer barrier); the pre path with every plan made arrived above
  if (!kPre || !pre_ok)
    mbar_arrive(sm.bar(kBPlanDone));
  // TMA panels: the tile masks of every item of the CTA, once, before the first item
  if (tma) {
    static_assert(kTokTilesMax <= 16, "16 tiles of an item at most");
#pragma unroll 1
    for (int r = 0; r < nk && r < C::kPlanBufs; ++r) {
      const int kr = cta + grid * r, ur = kr / a.G, gr = kr - ur * a.G;
      int nsr = nsel_r[0], par = past_r[0];
#pragma unroll
      for (int q = 1; q < C::kPlanBufs; ++q)
        if (q == r) {
          nsr = nsel_r[q];
          par = past_r[q];
        }
      const int ntr = (nsr + kTileBlocks - 1) / kTileBlocks, tps = kTokTilesMax / a.G;
      const int tr0 = min(gr * tps, ntr), tr1 = min((gr + 1) * tps, ntr);
      uint32_t *tm = sm.tmeta(r);
      for (int t = pt; t < tr1 - tr0; t += kProdThreads) {
        const int *eb = sm.ent_blk(r) + (tr0 + t) * kTileBlocks;
        uint32_t mk = 0u, inj = 0u;
#pragma unroll
        for (int e = 0; e < kTileBlocks; ++e) {
          const int blk = eb[e];
          inj |= uint32_t(blk >= 0 && blk * kBlockRows + kBlockRows > par &&
                          blk * kBlockRows <= par + kTokPerReq - 1);
          if (blk >= 0 && par - blk * kBlockRows >= kBlockRows)
            mk |= 1u << e;
        }
        tm[t] = mk | (inj << 8);
      }
    }
    named_sync(kBarProd, kProdThreads);
  }
  // Q^T of a unit into buffer qbq (the Q8 records of its heads, polled for their arenas'
  // epochs: every record load of the thread first, the pending ones re-polled together, then every
  // record stored), then the group's commit and signal (q_full: this thread's arrival after its
  // stores and the proxy fence)
  const auto load_qt_layer = [&](int unit_q, int qbq) {
    const uint32_t qt = sm.qt_s(qbq);
    constexpr int kQPer = (kHeadsMax * 32 + kProdThreads - 1) / kProdThreads;
    const uint8_t *rec[kQPer];
    uint64_t lo[kQPer], hi[kQPer];
#pragma unroll
    for (int i = 0; i < kQPer; ++i) {
      const int idx = pt + kProdThreads * i, h = idx >> 5, l = idx & 31;
      rec[i] = nullptr;
      lo[i] = hi[i] = 0u;
      if (idx < kHeadsMax * 32 && h < a.heads) {
        const bool tl = h >= kLayerMainHeads;
        rec[i] = (tl ? a.arena_tail : a.arena_main) +
                 arena::qag_off(unit_q, a.head_base + (tl ? h - kLayerMainHeads : h), l);
        ld_rec_gpu(rec[i], lo[i], hi[i]);
      }
    }
    uint32_t pend = 0u;
#pragma unroll
    for (int i = 0; i < kQPer; ++i) {
      const int idx = pt + kProdThreads * i, h = idx >> 5;
      const uint32_t tag = h >= kLayerMainHeads ? a.tail_epoch : a.epoch;
      if (rec[i] != nullptr && uint32_t(hi[i] >> 32) != tag)
        pend |= 1u << i;
    }
    while (pend != 0u) {
      // a 32 ns back-off between the re-poll rounds of the Q8 records still pending (each round
      // re-loads up to 7 records per producer thread): less L2 polling traffic while QKFIN, whose
      // partial loads and record stores these records wait for, is still running; every record is
      // validated by its own tag
      __nanosleep(32);
#pragma unroll
      for (int i = 0; i < kQPer; ++i)
        if ((pend >> i) & 1u)
          ld_rec_gpu(rec[i], lo[i], hi[i]);
#pragma unroll
      for (int i = 0; i < kQPer; ++i) {
        const int idx = pt + kProdThreads * i, h = idx >> 5;
        const uint32_t tag = h >= kLayerMainHeads ? a.tail_epoch : a.epoch;
        if (((pend >> i) & 1u) && uint32_t(hi[i] >> 32) == tag)
          pend &= ~(1u << i);
      }
    }
#pragma unroll
    for (int i = 0; i < kQPer; ++i) {
      const int idx = pt + kProdThreads * i, h = idx >> 5, l = idx & 31;
      if (rec[i] != nullptr)
        sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
               make_uint2(uint32_t(lo[i]), uint32_t(lo[i] >> 32)));
    }
    cp_async_commit(); // (an empty group: the pending-group accounting is the same)
    push_group(a, sm, ps, PendingGroup{1, uint32_t(qbq), 0, 0, 0, 0}, keep, pt);
    ++ps.qitem;
  };
  bool qt_next_pre = false; // the next item's Q^T was loaded during the current item
  int qb_pre = 0;           // and its buffer
  for (;;) {
    if (r_item >= nk)
      break;
    const int k = cta + grid * r_item;
    const int pb = r_item; // the item's plan buffer
    // the item's K blocks are loaded evict-first (read by the eight tokens of its request within a
    // few tiles). A cache hint only (no value or order)
    const uint64_t kpol = l2_evict_first();
    const int unit = k / a.G, g = k - unit * a.G;
    const int req = unit / kTokPerReq, tokj = unit % kTokPerReq;
    int past = past_r[0]; // loaded with the plan (past_r)
#pragma unroll
    for (int r = 1; r < C::kPlanBufs; ++r)
      if (r == r_item)
        past = past_r[r];
    flush_pending(a, sm, ps, pt); // before blocking on a Q^T buffer
    // ---- plan: the segment's tile range ----
    int nsel = nsel_r[0];
#pragma unroll
    for (int r = 1; r < C::kPlanBufs; ++r)
      if (r == r_item)
        nsel = nsel_r[r];
    const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
    const int tps = kTokTilesMax / a.G;
    const int t0 = min(g * tps, ntile_all), t1 = min((g + 1) * tps, ntile_all);
    if (t0 >= t1) {
      // an item without a tile (nsel = 0): an empty record, the arrival, and the merge when last
      for (int col = pt; col < C::kNCol; col += kProdThreads)
        if (col_valid<C>(col, a.heads))
          *seg_lse_at<C>(a, unit, g, col) = -INFINITY;
      named_sync(kBarProd, kProdThreads);
      if (pt == 0) {
        __threadfence();
        const uint32_t old = atom_add_acq_rel_gpu(a.seg_cnt + unit, 1u);
        fl[1] = old == uint32_t(a.G) * a.use - 1u;
      }
      named_sync(kBarProd, kProdThreads);
      if (fl[1])
        merge_segments<C>(a, unit, pt >> 5, kProdThreads / 32, pt & 31, kBarProd, kProdThreads);
      ++r_item;
      continue;
    }
    // the item's Q^T buffer: the one its Q^T was preloaded into during the previous item (qb_pre),
    // else the next
    const int qb = qt_next_pre ? qb_pre : int(ps.qitem % uint32_t(C::kNQ));
    // ---- tiles and the item's Q^T (TMA: the per-tile block masks of every item were made before
    //   the first item) ----
    // the CTA's first item (TMA panels) issues its leading whole-TMA tiles (tile meta 0xff:
    // eight history blocks by TMA, no cp.async row, no K8 injection), at most kEarlyTilesMax,
    // before its Q^T polls: their K panels do not depend on Q^T, so the loads overlap the wait for
    // the QKFIN records instead of following it (the issuer waits q_full at the item's first tile).
    // A tile with an injection (it polls the K8 records) or cp.async rows ends the early
    // run, so Q^T is never queued behind a K8 poll. Step st == early loads Q^T; every other step is
    // one tile in order. Later items load Q^T first (their tiles would wait for the previous item's
    // slots).
    int early = 0;
    if (tma && r_item == 0) {
      const uint32_t *tm = sm.tmeta(pb);
      while (early < kEarlyTilesMax && early < t1 - t0 && tm[early] == 0xffu)
        ++early;
    }
    for (int st = 0; st <= t1 - t0; ++st) {
      if (st == early) {
        // ---- Q^T of the item: loaded during the previous item (qt_next_pre) or here, once the
        //   buffer's previous use (item r - 2) released it ----
        if (!qt_next_pre) {
          if (ps.qitem >= uint32_t(C::kNQ))
            mbar_wait(sm.bar(kBQEmpty + qb), ((ps.qitem / uint32_t(C::kNQ)) - 1u) & 1u);
          load_qt_layer(unit, qb);
        }
        qt_next_pre = false;
        continue;
      }
      const int ti = t0 + (st < early ? st : st - 1);
      // the next item's Q^T, loaded by every producer thread at the start of this item's tile t0
      // + kQtPreTile (its records were published by QKFIN long before: the item's first tiles
      // follow the CTA's own QKFIN tasks), into the other Q^T buffer: no wait on its q_empty (the
      // CTA's second item: first use of that buffer). The next item then starts its tiles at once
      // (its Q^T step is skipped). Every producer thread derives the same decision (the item
      // count, this tile index).
      if (r_item + 1 < nk && r_item + 1 < C::kPlanBufs && ps.qitem < uint32_t(C::kNQ) &&
          ti == t0 + kQtPreTile && st != early) {
        qb_pre = int(ps.qitem % uint32_t(C::kNQ));
        load_qt_layer((cta + grid * (r_item + 1)) / a.G, qb_pre);
        qt_next_pre = true;
      }
      const uint32_t j = ps.tile;
      const int slot = int(j % uint32_t(C::kPanelSlots));
      // A tile whose eight blocks all come by TMA (no cp.async, no K8 injection): one producer
      // warp, warp j % 3 of the group, takes it (TileInfo, the 32 boxes, the slot's arrivals: its
      // 32 lanes plus one arrival of count kProdThreads - 32 for the other two warps, which skip
      // the tile). Every producer thread derives the same decision from the item's tile masks;
      // the other tiles keep the 96-thread path below.
      if (tma && sm.tmeta(pb)[ti - t0] == 0xffu) {
        if ((pt >> 5) == int(j % 3u)) {
          const int ln = pt & 31;
          // the slot's panel bytes first: once the slot's free barrier (o_full: every MMA that
          // read the panel completed) is observed, the tile's boxes go out; the TileInfo stores
          // follow after its release waits (p_full, info_free: in practice complete before
          // o_full, which follows PV(j - kPanelSlots), itself after p_full; the issuer's
          // info_free precedes its p_full wait), so the boxes do not wait for the TileInfo
          // stores. panel_full(slot) completes only after the 96 arrivals below (made after the
          // TileInfo stores) and the boxes' bytes; its previous phase completed before QK(j -
          // kPanelSlots), which o_full follows.
          if (j >= uint32_t(C::kPanelSlots))
            mbar_wait(sm.bar(panel_free_bar<C>(slot)), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
          const uint32_t full = sm.bar(kBPanelFull + slot), fullhi = sm.bar(kBPanelHi + slot);
          // region 0's boxes complete on panel_full, region 1's on panel_hi (16 KiB each); both
          // phases of tile j - kPanelSlots completed before QK(j - kPanelSlots), which the wait
          // above follows
          if (ln == 0) {
            mbar_expect_tx(full, uint32_t(kTileBlocks) * uint32_t(kBlockRows * 128));
            mbar_expect_tx(fullhi, uint32_t(kTileBlocks) * uint32_t(kBlockRows * 128));
          }
          __syncwarp();
          if (ln < kRegionsPerBlock * kTileBlocks) { // two {128 B, 16 rows} boxes per block
            // the eight region-0 boxes first (lanes 0..7), then the region-1 boxes (lanes 8..15)
            const int e = ln & 7, reg = ln >> 3;
            const int y = int((sm.ent_addr(pb)[ti * kTileBlocks + e] - a.kpool) / kKDim);
            tma_load_2d_hint(sm.panel_s(slot) + uint32_t(reg) * kRegionBytes +
                                 uint32_t(e) * uint32_t(kBlockRows * 128),
                             a.k_tmap, 128 * reg, y, reg == 0 ? full : fullhi, kpol);
          }
          if (j >= uint32_t(C::kPanelSlots))
            slot_info_wait<C>(sm, slot, j);
          TileInfo *info = sm.info(slot);
          if (ln < kTileBlocks)
            info->blk[ln] = sm.ent_blk(pb)[ti * kTileBlocks + ln];
          if (ln == 0) {
            info->past = past;
            info->tok = tokj;
            // a whole-TMA tile: every block lies wholly below past (tmeta 0xff), so every key is
            // valid: kFullKeys
            info->flags = (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0) | kFullKeys;
            info->unit = unit;
            info->g = g;
            info->qb = qb;
            info->req = req;
          }
          mbar_arrive(full);
          mbar_arrive(fullhi);
          if (ln == 0) {
            mbar_arrive_count(full, uint32_t(kProdThreads - 32));
            mbar_arrive_count(fullhi, uint32_t(kProdThreads - 32));
          }
        }
        ++ps.tile;
        continue;
      }
      // TMA panels: as the whole-TMA path, the tile's data first. After the slot's free
      // barrier (o_full), producer warp 0 issues the tile's whole-block boxes and every producer
      // thread its cp.async rows (block ids and row addresses from the item's plan, the same values
      // the TileInfo gets); then the TileInfo release waits, the TileInfo stores and the producer
      // barrier (the K8 injection reads the TileInfo after it), then the commit.
      if (tma) {
        if (j >= uint32_t(C::kPanelSlots))
          mbar_wait(sm.bar(panel_free_bar<C>(slot)), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
        const uint32_t panel = sm.panel_s(slot);
        const uint32_t meta = sm.tmeta(pb)[ti - t0];
        const uint32_t tma_mask = meta & 0xffu;
        const bool inject = (meta >> 8) != 0u;
        if (tma_mask != 0u &&
            pt < 32) { // producer warp 0: lane 2 e + region issues that box of block e
          const uint32_t full = sm.bar(kBPanelFull + slot), fullhi = sm.bar(kBPanelHi + slot);
          if (pt == 0) {
            mbar_expect_tx(full, uint32_t(__popc(tma_mask)) * uint32_t(kBlockRows * 128));
            mbar_expect_tx(fullhi, uint32_t(__popc(tma_mask)) * uint32_t(kBlockRows * 128));
          }
          __syncwarp();
          const int e = pt >> 1, reg = pt & 1; // two {128 B, 16 rows} boxes per block
          if (pt < kRegionsPerBlock * kTileBlocks && ((tma_mask >> e) & 1u)) {
            const int y = int((sm.ent_addr(pb)[ti * kTileBlocks + e] - a.kpool) / kKDim);
            tma_load_2d_hint(panel + uint32_t(reg) * kRegionBytes +
                                 uint32_t(e) * uint32_t(kBlockRows * 128),
                             a.k_tmap, 128 * reg, y, reg == 0 ? full : fullhi, kpol);
          }
        }
        for (uint32_t rest = ~tma_mask & 0xffu; rest != 0u;
             rest &= rest - 1u) { // the other blocks: cp.async rows
          const int e = __ffs(int(rest)) - 1;
          const int blk = sm.ent_blk(pb)[ti * kTileBlocks + e];
          const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
          const uint8_t *rows = sm.ent_addr(pb)[ti * kTileBlocks + e];
          for (int i = pt; i < kBlockRows * 16; i += kProdThreads) {
            const int r = i >> 4, c16 = i & 15, R = e * kBlockRows + r;
            const bool live = r < hist;
            const uint8_t *src = live ? rows + size_t(r) * kKDim + c16 * 16 : a.zero16;
            cp_async_16_zfill(panel + panel_off(R, c16), src, live ? 16u : 0u);
          }
        }
        if (j >= uint32_t(C::kPanelSlots))
          slot_info_wait<C>(sm, slot, j);
        TileInfo *info = sm.info(slot);
        if (pt < kTileBlocks)
          info->blk[pt] = sm.ent_blk(pb)[ti * kTileBlocks + pt];
        if (pt == 0) {
          info->past = past;
          info->tok = tokj;
          info->flags = (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0);
          info->unit = unit;
          info->g = g;
          info->qb = qb;
          info->req = req;
        }
        named_sync(kBarProd, kProdThreads);
        cp_async_commit();
        push_group(a, sm, ps, PendingGroup{2, j, slot, int(inject), req, past}, keep, pt);
        ++ps.tile;
        continue;
      }
      if (j >= uint32_t(C::kPanelSlots))
        slot_reuse_wait<C>(sm, slot, j);
      TileInfo *info = sm.info(slot);
      if (pt < kTileBlocks)
        info->blk[pt] = sm.ent_blk(pb)[ti * kTileBlocks + pt];
      if (pt == 0) {
        info->past = past;
        info->tok = tokj;
        info->flags = (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0);
        info->unit = unit;
        info->g = g;
        info->qb = qb;
        info->req = req;
      }
      named_sync(kBarProd, kProdThreads);
      // no TMA map: every block of the tile by cp.async rows; gather: chunk i = row R (= 16 e + r)
      // x 16 + c16, rows beyond the block's history zero-filled
      const uint32_t panel = sm.panel_s(slot);
      bool inject = false;
#pragma unroll
      for (int e = 0; e < kTileBlocks; ++e) {
        const int blk = info->blk[e];
        inject |= blk >= 0 && blk * kBlockRows + kBlockRows > past &&
                  blk * kBlockRows <= past + kTokPerReq - 1;
      }
      for (int e = 0; e < kTileBlocks; ++e) {
        const int blk = info->blk[e];
        const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
        for (int i = pt; i < kBlockRows * 16; i += kProdThreads) {
          const int r = i >> 4, c16 = i & 15, R = e * kBlockRows + r;
          const bool live = r < hist;
          const uint8_t *rows = sm.ent_addr(pb)[ti * kTileBlocks + e];
          const uint8_t *src = live ? rows + size_t(r) * kKDim + c16 * 16 : a.zero16;
          cp_async_16_zfill(panel + panel_off(R, c16), src, live ? 16u : 0u);
        }
      }
      cp_async_commit();
      push_group(a, sm, ps, PendingGroup{2, j, slot, int(inject), req, past}, keep, pt);
      ++ps.tile;
    }
    ++r_item;
  }
  flush_pending(a, sm, ps, pt);
  // end marker: one more slot, no gather
  {
    const uint32_t j = ps.tile;
    const int slot = int(j % uint32_t(C::kPanelSlots));
    if (j >= uint32_t(C::kPanelSlots))
      slot_reuse_wait<C>(sm, slot, j);
    if (pt == 0)
      sm.info(slot)->flags = kEnd;
    mbar_arrive(sm.bar(kBPanelFull + slot));
  }
}

// =====================================================================================================================
// MMA issuer (warp 11, lane 0).
// =====================================================================================================================
// The issuer's trailing commits. The end marker (tile nt) waits the panel's free barrier
// (panel_free_bar: o_full here, kNB == kPanelSlots) of tile nt - kPanelSlots only and a Q^T
// buffer's q_empty is waited only by that buffer's next load, so the free barrier of the last
// kPanelSlots - 1 tiles and q_empty of the last kNQ items have no waiter. The phase end invalidates
// these barriers and the next phase reuses their bytes (OPROJ B stages / ring slots), so the issuer
// waits each of these phases first: phase t / kPanelSlots of slot t % kPanelSlots completes once
// tile t's MMAs completed, phase q / kNQ of buffer q % kNQ once item q's last QK completed (one
// outstanding phase per barrier: every earlier one was waited by the producer's reuse).
template <class C>
__device__ __forceinline__ void issuer_drain(const Smem<C> &sm, uint32_t nt, uint32_t nq) {
  constexpr uint32_t kS = uint32_t(C::kPanelSlots), kQ = uint32_t(C::kNQ);
#pragma unroll 1
  for (uint32_t t = nt > kS - 1u ? nt - (kS - 1u) : 0u; t < nt; ++t)
    mbar_wait(sm.bar(panel_free_bar<C>(int(t % kS))), (t / kS) & 1u);
#pragma unroll 1
  for (uint32_t q = nq > kQ ? nq - kQ : 0u; q < nq; ++q)
    mbar_wait(sm.bar(kBQEmpty + int(q % kQ)), (q / kQ) & 1u);
}
// Run by all 32 lanes of warp 11 (converged): every lane waits the barriers (each its own acquire),
// reads the tile's TileInfo words (the same values in every lane: qk_l; the TMEM base made
// warp-uniform from lane 0 by __shfl_sync) and computes the same descriptors; the MMAs and commits
// are issued once per warp by an elected lane (mma8_wo, mma8_alt_wait_commit_wo, tc_commit_w); lane
// 0 makes the issuer's info_free arrival after a __syncwarp.
template <class C> __device__ void issuer_loop(const Smem<C> &sm, uint32_t tmem, int lane) {
  tmem = __shfl_sync(0xffffffffu, tmem, 0);
  // QK over N = 24 Q^T rows (kind::f8f6f4, cta_group::1: N in steps of 8): the softmax reads S^T
  // columns 0 .. kExpCols - 1 = 19 only, and each QK MMA then reads 24 x 32 B of Q^T from shared
  // memory instead of 32 x 32 B (the item's tile loop is bound by the MMAs' operand reads); S^T
  // columns 24 .. 31 are not written (never read)
  constexpr int kQkN = 24;
  static_assert((kHeadsMax + 1) / 2 * 2 <= kQkN && kQkN % 8 == 0, "QK N covers the exp columns");
  constexpr uint32_t kIdQk = idesc_f8(128, kQkN, false, false);
  constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
  constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
  uint32_t qi = 0;
  uint32_t nt = 0u; // tiles issued; the end marker is tile nt
  // The tile loop with lookahead: QK(j + 1) into the next S^T buffer while the softmax of tile j
  // runs (kNB buffers, S^T apart from O^T), then PV(j), with the tiles' slot / buffer index
  // (kPanelSlots == kNB) and phase parity as running counters (sq / pq for the QK tile, sp / pp for
  // the PV tile: t % kNB and (t / kNB) & 1; no division by kNB per call, as WG0's counters). QK's
  // eight K32 steps and its s_full commit from one elect after both region phases (mma8_wo: step
  // descriptors formed in the asm from the step-0 low words); PV's 4 + 4 K32 steps and its o_full
  // commit from one elect, its p_full(b) wait (P^T written, S^T read, previous O^T read) and
  // tcgen05.fence::after_thread_sync inside the MMA block (mma8_alt_wait_commit_wo).
  static_assert(C::kPanelSlots == C::kNB, "issuer: one slot / buffer index per tile");
  static_assert(kRegionBytes % 16u == 0u && (uint32_t(C::kNCol) * 128u) % 16u == 0u,
                "step offsets in 16-B units");
  const auto qk_l = [&](uint32_t j, uint32_t sb, uint32_t ph) -> bool {
    const int slot = int(sb), b = int(sb);
    mbar_wait(sm.bar(kBPanelFull + slot), ph);
    const TileInfo &ti = *sm.info(slot);
    // the tile's flags and Q^T buffer read by every lane directly: every lane passed the same
    // panel_full wait (the producers' TileInfo stores precede their arrivals), so every lane
    // reads the same values (warp-uniform branches); both loads go out together, no shuffle
    // round trips
    const int flags = ti.flags, qb = ti.qb;
    if (flags & kEnd)
      return false;
    if (flags & kFirst) {
      mbar_wait(sm.bar(kBQFull + qb), (qi / uint32_t(C::kNQ)) & 1u);
      ++qi;
    }
    // S^T buffer b read out by WG0 (tile j - kNB) without an s_free wait: this thread already
    // waited p_full(b) of tile j - kNB (pv_l(j - kNB) precedes qk_l(j) in its program), and each
    // WG0 warp makes its p_full arrival after its S^T tcgen05.ld, tcgen05.wait::ld and
    // tcgen05.fence::before_thread_sync (softmax_loop); the tc_fence_after below then orders this
    // QK's write of the buffer after those reads
    tc_fence_after();
    const uint32_t panel = sm.panel_s(slot), qt = sm.qt_s(qb);
    // the step-0 descriptors once (desc_k_panel / desc_q: step k at + (k >> 2) region / Q^T
    // block + (k & 3) 32 B, formed in the asm)
    const uint64_t a0 = desc_k_panel(panel, 0), b0 = desc_q(qt, C::kNCol, 0);
    const uint32_t alo = uint32_t(a0), ahi = uint32_t(a0 >> 32), blo = uint32_t(b0),
                   bhi = uint32_t(b0 >> 32);
    const uint32_t dq = tmem + C::tm_s(b);
    // both regions' phases first (panel_hi(slot): region 1, dims 128..255), then the eight K32
    // steps and the s_full commit from one elect
    mbar_wait(sm.bar(kBPanelHi + slot), ph);
    tc_fence_after();
    mma8_wo<kRegionBytes / 16u, uint32_t(C::kNCol) * 128u / 16u>(dq, alo, ahi, blo, bhi, kIdQk,
                                                                 sm.bar(kBSFull + b));
    if (flags & kLast)
      tc_commit_w(sm.bar(kBQEmpty + qb));
    return true;
  };
  const auto pv_l = [&](uint32_t j, uint32_t sb, uint32_t ph) {
    const int slot = int(sb), b = int(sb);
    // the issuer's TileInfo reads of tile j (qk_l(j), program-ordered before) are done: its
    // info_free arrival, before the p_full wait (the issuer usually waits for the softmax there)
    __syncwarp(); // every lane's TileInfo reads of tile j (qk_l) precede lane 0's info_free
                  // arrival
    if (lane == 0)
      mbar_arrive(sm.bar(kBInfoFree + slot));
    const uint32_t panel = sm.panel_s(slot), pt = sm.pt_s(b);
    // the step-0 descriptors once (desc_v_panel: + 4,096 k; desc_p: + 1,024 k, formed in the asm)
    const uint64_t v1 = desc_v_panel(panel, 1, 0), v3 = desc_v_panel(panel, 3, 0),
                   p0 = desc_p(pt, 0);
    mma8_alt_wait_commit_wo(sm.bar(kBPFull + b), ph, tmem + C::tm_o128(b), tmem + C::tm_o64(b),
                            uint32_t(v1), uint32_t(v3), uint32_t(v1 >> 32), uint32_t(v3 >> 32),
                            uint32_t(p0), uint32_t(p0 >> 32), kIdPv128, kIdPv64,
                            sm.bar(kBOFull + b));
  };
  if (!qk_l(0u, 0u, 0u))
    return;
  uint32_t sq = 1u, pq = 0u; // tile j + 1 (QK)
  uint32_t sp = 0u, pp = 0u; // tile j (PV)
  for (uint32_t j = 0;; ++j) {
    const bool more = qk_l(j + 1u, sq, pq);
    pv_l(j, sp, pp);
    if (++sq == uint32_t(C::kNB)) {
      sq = 0u;
      pq ^= 1u;
    }
    if (++sp == uint32_t(C::kNB)) {
      sp = 0u;
      pp ^= 1u;
    }
    if (!more) {
      nt = j + 1u;
      break;
    }
  }
  issuer_drain(sm, nt, qi);
}

// =====================================================================================================================
// WG0: softmax (warps 0..3; lane = key 32 w + lane).
// =====================================================================================================================
// The max of v over the warp (every lane gets it): one redux.sync.max.f32 (sm_100a+). Volatile: the
// results are used under lane == 0 only, and a non-volatile asm could be sunk into that branch (a
// full-mask .sync collective executed by one lane).
__device__ __forceinline__ float warp_max_f32(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}
// ---- warp-level transposed reductions: v[i] (i < 32) of every lane -> lane L holds op over the
//   lanes of v[L] ----
template <bool kMax> __device__ __forceinline__ float xreduce32(float (&v)[32], int lane) {
#pragma unroll
  for (int o = 16, half = 16; o >= 1; o >>= 1, half >>= 1) {
    const bool hi = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < half; ++i) {
      const float send = hi ? v[i] : v[i + half];
      const float keep = hi ? v[i + half] : v[i];
      const float recv = __shfl_xor_sync(0xffffffffu, send, o);
      v[i] = kMax ? fmaxf(keep, recv) : __fadd_rn(keep, recv);
    }
  }
  return v[0];
}
constexpr int kExpCols =
    (kHeadsMax + 1) / 2 * 2; // 20: the softmax's exp columns of the layer item (pairs)
// the WG0 warp that stores the tile's ItemHdr and column-offset (mc) row: warp 2 (SM sub-partition
// 2), not warp 0, which lies on the softmax's per-tile critical path on B300 (the stores would be
// extra work beside its keys)
constexpr int kHdrWarp = 2;
// declared here, defined with oimg_direct (the WG1 epilogue): one O-image coding unit, the CTA's
// item count
template <class C>
__device__ __forceinline__ void oimg_unit(const ItemArgs &a, const Smem<C> &sm, int unit, int u);
template <class C> __device__ __forceinline__ int cta_items(const ItemArgs &a, int cta, int grid);
template <class C>
__device__ void softmax_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                             int lane, int cta, int grid) {
  static_assert(C::kChunks == 1 && kExpCols >= kHeadsMax && kExpCols % 2 == 0, "exp columns");
  const int key = warp * 32 + lane, e = key >> 4, r = key & 15;
  int last_unit = -1; // the unit (token) of the CTA's last item
  // j % kNB and (j / kNB) & 1 kept as running counters (b5, ph5: the slot / buffer and the phase
  // parity of tile j; kPanelSlots == kNB), instead of a division by 5 per tile: the same values
  static_assert(C::kPanelSlots == C::kNB, "softmax_loop: one slot / buffer index per tile");
  uint32_t b5 = 0u, ph5 = 0u;
  for (uint32_t j = 0;;
       ++j, b5 = b5 + 1u == uint32_t(C::kNB) ? 0u : b5 + 1u, ph5 ^= (b5 == 0u ? 1u : 0u)) {
    const int slot = int(b5), b = int(b5);
    mbar_wait(sm.bar(kBPanelFull + slot), ph5);
    const TileInfo &ti = *sm.info(slot);
    const int flags = ti.flags;
    // buffer b of tile j - kNB merged; unconditional: for j < kNB (ph5 = 0) the parity 1 names the
    // phase before the barrier's first one, which counts as complete, so the wait passes at once
    mbar_wait(sm.bar(kBOFree + b), ph5 ^ 1u);
    if (flags & kEnd) {
      if (warp == kHdrWarp && lane == 0) // WG0 warp kHdrWarp
        sm.hdr(b)->flags = kEnd;
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(sm.bar(kBPFull + b));
        mbar_arrive(sm.bar(kBStatsFull + b)); // WG1 waits stats_full for the end marker's ItemHdr
      }
      break;
    }
    // the ItemHdr fields of the tile read here (TileInfo, valid after panel_full), since the p_full
    // arrival (the TileInfo release) precedes the ItemHdr stores
    const int t_unit = ti.unit, t_g = ti.g, t_req = ti.req, t_tok = ti.tok;
    if (flags & kLast)
      last_unit = ti.unit;
    mbar_wait(sm.bar(kBSFull + b), ph5);
    tc_fence_after();
    const uint32_t s_t = tmem_at(tmem + C::tm_s(b), warp, 0u);
    const uint32_t pt = sm.pt_s(b);
    for (int ch = 0; ch < C::kChunks; ++ch) {
      float s[32];
      // only the kExpCols = 20 columns that can be live are read (x16 + x4); the others are never
      // used (redux, exp and sums cover columns 0..19), so they are set to -inf
      static_assert(kExpCols == 20, "S columns 0..19");
      float s16[16], s4[4];
      tmem_ld_x16(s_t + uint32_t(32 * ch), s16);
      tmem_ld_x4(s_t + uint32_t(32 * ch + 16), s4);
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 16; ++i)
        s[i] = s16[i];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        s[16 + i] = s4[i];
#pragma unroll
      for (int i = 20; i < 32; ++i)
        s[i] = -INFINITY;
      if (ch == C::kChunks - 1) {
        // the S^T reads (waited above) ordered before the warp's later thread-sync operations; no
        // s_free arrival, the issuer's QK(j + kNB) follows its p_full(b) wait of this tile
        // (issuer_loop qk_l)
        tc_fence_before();
      }
      // valid columns of this key in the chunk, computed by the masking branch below (kFullKeys
      // tiles skip it)
      uint32_t vbits = 0u;
      // vbits is 0 or (1 << heads) - 1 with heads = 16 + ta >= 16, so bit 0 decides columns 0..15;
      // the columns from kExpCols on are not read (redux, exp and sums cover the exp columns); a
      // kFullKeys tile (warp-uniform: the slot's TileInfo) skips the masking: every key is valid
      // (vbits = (1 << heads) - 1 for every key), so it would only set the columns heads ..
      // kExpCols - 1 (padding heads: none for ta = 4, up to four for ta = 0; Q^T rows of zeros, S =
      // 0) to -inf; those columns are never output (col_valid: the O image's head slots past heads
      // are coded as zero, the segment rows are not stored), and each column's max, exps, sums and
      // merge are its own, so every output is the same; column kExpCols - 1 = 19 likewise (computed
      // as every other column)
      if (!(flags & kFullKeys)) {
        // the key's validity (the tile's TileInfo words) only for the tiles that mask
        const int past_l = ti.past, blk_l = ti.blk[e], pos_l = blk_l * kBlockRows + r;
        const bool ok_l =
            blk_l >= 0 && pos_l <= past_l + kTokPerReq - 1 && pos_l <= past_l + ti.tok;
        vbits = ok_l ? (a.heads >= 32 ? 0xffffffffu : ((1u << a.heads) - 1u)) : 0u;
        const bool kv = (vbits & 1u) != 0u;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
          if (i < 16)
            s[i] = kv ? s[i] : -INFINITY;
          else if (i < kExpCols)
            s[i] = ((vbits >> i) & 1u) ? s[i] : -INFINITY;
        }
      }
      // rmax double-buffered by tile parity (WG0 has one barrier per tile: a warp writes the buffer
      // of tile j + 2 only after every warp passed the barrier of tile j + 1, i.e. after every read
      // of tile j's buffer)
      float *rmax = sm.red(0, int(j & 1u));
      // the warp's max of each exp column by redux.sync.max.f32 (max is exact and order-free); the
      // columns from kExpCols on are -inf for every key (past every rank's heads)
      static_assert(kExpCols % 4 == 0, "exp columns in float4 groups");
      // every exp column by its redux, column kExpCols - 1 = 19 included: it is head 19 of a rank
      // with kTailMaxHeads = 4 tail heads (the ABI's domain, a.heads = 20); for fewer heads its
      // Q^T row is zero padding (S = 0, or -inf where masked: max -inf, a dead column in that
      // tile), its max, exps, P codes, sums and merge are its own, never NaN, and it is never
      // stored (col_valid) -- the other columns' values do not depend on it
      static_assert(kHeadsMax == kExpCols, "column 19 is the last possible head");
      {
        float r[kExpCols];
#pragma unroll
        for (int i = 0; i < kExpCols; ++i)
          r[i] = warp_max_f32(s[i]);
        // lane 0 stores the warp's five 16-B groups of columns 0..19 (every lane holds every redux
        // result): five store instructions, no per-lane group selection; columns 20..31 of both
        // parity rows hold the constant -inf written once by item_setup
        if (lane == 0) {
          const uint32_t dst = smem_u32(rmax + warp * 32);
#pragma unroll
          for (int k = 0; 4 * k < kExpCols; ++k)
            sts_128(dst + 16u * uint32_t(k),
                    make_uint4(__float_as_uint(r[4 * k]), __float_as_uint(r[4 * k + 1]),
                               __float_as_uint(r[4 * k + 2]), __float_as_uint(r[4 * k + 3])));
        }
      }
      named_sync(kBarWg0, 128);
      const float m =
          fmaxf(fmaxf(rmax[lane], rmax[32 + lane]), fmaxf(rmax[64 + lane], rmax[96 + lane]));
      const float mc = m == -INFINITY ? -INFINITY : __fmul_rn(m, a.c);
      uint32_t w[8];
      // the exp argument s c - mc of a column pair by mul.rn.f32x2 / sub.rn.f32x2 (the same
      // two roundings per element), without the s == -inf select: a masked s gives ex2(-inf) = +0
      // exactly, and a fully masked column (mc = -inf) is broadcast as 0 (every s of it is -inf),
      // so p = +0 (E4M3 code 0), as with a select on s == -inf. mcb is selected on m itself (mc ==
      // -inf exactly when m == -inf): the same value as mc's select chain, one dependent select
      // less ahead of the broadcast store below
      const float mcb = m == -INFINITY ? 0.f : __fmul_rn(m, a.c);
      uint64_t cc = 0u;
      asm("mov.b64 %0, {%1, %1};" : "=l"(cc) : "f"(a.c));
      // every exp column's offset mcb (lane i holds column i's) through the warp's row of the
      // unused sum rows of the reduction buffer (the column sums go to fin): one shared store per
      // lane, the warp barrier, five broadcast 16-B loads, instead of 20 shuffles; the same values.
      // The row is rewritten at the next tile only after the WG0 named barrier, which every lane
      // passes after these loads.
      float mcv[kExpCols];
      {
        float *mcs = sm.red(1, 0) + warp * 32;
        mcs[lane] = mcb;
        __syncwarp();
        const uint32_t ms = smem_u32(mcs);
#pragma unroll
        for (int g = 0; g < kExpCols / 4; ++g) {
          const uint4 v = lds_128(ms + 16u * uint32_t(g));
          mcv[4 * g] = __uint_as_float(v.x);
          mcv[4 * g + 1] = __uint_as_float(v.y);
          mcv[4 * g + 2] = __uint_as_float(v.z);
          mcv[4 * g + 3] = __uint_as_float(v.w);
        }
      }
      // x: the unquantized FP32 p of the key's columns (the summands of l, the column sums below)
      float x[32];
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        // (compile time) the columns from kExpCols on lie past every rank's heads (kHeadsMax = 20):
        // their S is -inf, so p = 0 and the pair code 0 without the exp
        uint32_t pair = 0u;
        x[i] = 0.f;
        x[i + 1] = 0.f;
        if (i < kExpCols) {
          const float mc0 = mcv[i], mc1 = mcv[i + 1]; // from shared memory (above)
          float a0, a1;
          asm("{\n\t.reg .b64 sv, mv, tv, dv;\n\tmov.b64 sv, {%2, %3};\n\tmov.b64 mv, {%5, %6};\n\t"
              "mul.rn.f32x2 tv, sv, %4;\n\tsub.rn.f32x2 dv, tv, mv;\n\tmov.b64 {%0, %1}, dv;\n\t}"
              : "=f"(a0), "=f"(a1)
              : "f"(s[i]), "f"(s[i + 1]), "l"(cc), "f"(mc0), "f"(mc1));
          // the pair's exps in FP32, ex2.approx.ftz.f32 of each argument (tc_exp2: arguments
          // <= 0 as s c <= m c, so p in [0, 1]; -inf -> +0), then the E4M3 pair code from the FP32
          // p (cvt.rn.satfinite.e4m3x2.f32, e4m3x2_from_f32: column i in the low byte): the
          // whole-range kernel's p and P codes
          x[i] = tc_exp2(a0);
          x[i + 1] = tc_exp2(a1);
          pair = e4m3x2_from_f32(x[i], x[i + 1]);
        }
        if ((i & 2) == 0)
          w[i >> 2] = pair;
        else
          w[i >> 2] |= pair << 16;
      }
      const uint32_t prow = pt + uint32_t(ch) * 4096u;
      sts_128(prow + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
      sts_128(prow + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
      // the warp's P^T rows are complete: their proxy fence and the p_full arrival here (the
      // issuer's PV(j) and QK(j + 2), the producers' TileInfo release: every lane's TileInfo
      // reads of the tile precede the __syncwarp), and the column statistics below (WG1's
      // finalize only) follow, published by stats_full after the loop
      fence_proxy_async_smem();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(kBPFull + b));
      // The warp's column sums of the unquantized FP32 p (x, the values P is quantized from), in
      // FP32 by the transposed tree of xreduce32 (lane bits 16, 8, 4, 2, 1: lane L ends with the
      // warp's sum of column L); the finalize adds the four warps' sums as ((w0 + w1) + w2) + w3:
      // the whole-range kernel's (attn/) l. The columns from kExpCols on sum to 0. Every lane
      // stores its column's sum into the warp's fin row.
      static_assert(C::kNCol == 32, "the fin row: 32 words, one per lane");
      float *fs = sm.fin(b);
      fs[warp * C::kNCol + lane] = xreduce32<false>(x, lane);
      if (warp == kHdrWarp) // WG0 warp kHdrWarp: the column offsets' row
        fs[4 * C::kNCol + lane] = mc;
    }
    // the tile's ItemHdr (from the fields read before p_full) and, after every lane's fin / mc
    // stores above, stats_full(b): WG1 reads the ItemHdr and the column statistics after its wait
    // on it
    if (warp == kHdrWarp && lane == 0) { // WG0 warp kHdrWarp
      ItemHdr *hd = sm.hdr(b);
      hd->flags = flags;
      hd->unit = t_unit;
      hd->g = t_g;
      hd->req = t_req;
      hd->tok = t_tok;
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBStatsFull + b));
  }
  // WG0 (idle once the CTA's tiles are done) codes units 128 .. 239 of the CTA's
  // last item's O image with WG1 (merge_loop: units 0 .. 127) between two consumer barriers
  // (barrier 1, the 256 WG0 + WG1 threads; unused otherwise in the item phase): the first orders
  // WG1's obuf stores before these reads, the second every unit's stores before WG1's release
  // arrival on kCntOImage. Both groups take this path exactly when the CTA has an item.
  if (cta_items<C>(a, cta, grid) > 0) {
    consumer_sync();
    oimg_unit<C>(a, sm, last_unit, 128 + warp * 32 + lane);
    consumer_sync();
  }
}

// The merge of W columns c0 .. c0 + W - 1 of one tile (WG1 thread: dims d128 and, lanes < 16, d64):
// merge_pair, the coefficient rows and merge_cols below.
static_assert(kHeadsMax <= 24, "the merge covers columns 0 .. 23");
// Two columns of one dim (f32x2): acc = fma(bi, p, RN(acc x a)) with the finalize's per-column
// merge weights (a = 2^(M - Mn), bi = 2^(mc - Mn) of the max-domain merge, the tiles' l applied
// once at the item's end through the division by W); the tile's O_s is not rounded to bf16
// first. a2 / bi2 the two columns' coefficients as 8-B pairs (low word = the first column).
__device__ __forceinline__ void merge_pair(float &acc0, float &acc1, float p0, float p1,
                                           uint64_t a2, uint64_t bi2) {
  asm("{\n\t.reg .b64 av, pv, qv, dv;\n\tmov.b64 av, {%2, %3};\n\tmov.b64 pv, {%4, %5};\n\t"
      "mul.rn.f32x2 qv, av, %6;\n\tfma.rn.f32x2 dv, %7, pv, qv;\n\tmov.b64 {%0, %1}, dv;\n\t}"
      : "=f"(acc0), "=f"(acc1)
      : "f"(acc0), "f"(acc1), "f"(p0), "f"(p1), "l"(a2), "l"(bi2));
}
// The WG1 warp's coefficient rows (structure of arrays, float [4][kNCol]: inv (not written), a, b,
// W), lane = column.
constexpr int kCfA = 1, kCfB = 2, kCfW = 3;
// The a / b coefficients of the tile's first merge chunk (columns 0 .. 15: the M128 rows' four 16-B
// groups and the parity-cb M64 row's four 8-B pairs), loaded by merge_loop right after the WG1
// barrier that publishes them and before its o_full wait, so their shared-memory round trip
// overlaps that wait and the O^T loads instead of following tcgen05.wait::ld. The same rows,
// addresses and values merge_cols loads itself for the other chunk.
struct CoefPre {
  uint4 pa[4], pb[4];
  uint2 qa[4], qb[4];
};
template <class C>
__device__ __forceinline__ void coef_pre_load(CoefPre &p, const float *cfs, const float *cfp,
                                              int cb) {
  const uint32_t cfs_s = smem_u32(cfs), cfp_s = smem_u32(cfp) + uint32_t(cb * 16) * 4u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p.pa[i] = lds_128(cfs_s + uint32_t(kCfA * C::kNCol + 4 * i) * 4u);
    p.pb[i] = lds_128(cfs_s + uint32_t(kCfB * C::kNCol + 4 * i) * 4u);
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    p.qa[k] = lds_64(cfp_s + uint32_t(kCfA * C::kNCol + 2 * k) * 4u);
    p.qb[k] = lds_64(cfp_s + uint32_t(kCfB * C::kNCol + 2 * k) * 4u);
  }
}
// kDirect: the item's last tile (the direct epilogue into obuf: G = 1 at every N of the instance)
// as a template argument (merge_loop dispatches once per tile on it), so each instance is compiled
// for one value: the item's non-last tiles run an instance without the W loads and obuf stores.
template <class C, int W, bool kDirect, bool kPre = false>
// the item's running accumulator of the thread's dims (ac: d128, ac64: d64; columns c0 .. c0 + W -
// 1) lives in registers across the item's tiles (merge_loop), instead of a tcgen05.ld / st round
// trip of the TMEM accumulator per tile: the same FP32 values and arithmetic (the item's first tile
// merges into +0 accumulators: fma(b, os, RN(+0 x a)) = fma(b, os, +0), merge_loop).
__device__ __forceinline__ void merge_cols(const Smem<C> &sm, const float *cfs, const float *cfp,
                                           int c0, const float (&pv)[W], const float (&pv64)[W / 2],
                                           float (&ac)[W], float (&ac64)[W / 2], int d128, int d64h,
                                           int cb, int lane, const CoefPre *pre = nullptr) {
  static_assert(!kPre || W == 16,
                "the preloaded coefficients are the first chunk's (columns 0 .. 15)");
  // dims 0..127 (M128): one dim d128 per thread, the W columns (32x32b) in f32x2 column pairs. Dims
  // 128..191 (M64, TMEM lanes 0..15 of the quarter): the 16x64b shape, so all 32 threads share
  // them: the thread's dim d64h = 128 + 16 q + ((lane >> 2) + 8 (lane & 1)) and the W / 2 columns
  // c0 + 2 k + cb, cb = (lane >> 1) & 1 (every (dim, column) of the chunk exactly once); f32x2
  // pairs of the thread's columns (c0 + 2 k + cb, c0 + 2 k + 2 + cb), the same arithmetic per value
  // as the M128 dims.
  static_assert(W == 16 || W == 4, "merge chunks");
  constexpr int H = W / 2;
  uint16_t *ob = sm.obuf();
  // pv / pv64: the chunk's O^T values, loaded by the caller (merge_loop issues both chunks'
  // tcgen05.ld before one tcgen05.wait::ld instead of a load / wait round trip per chunk)
  const uint32_t cfs_s = smem_u32(cfs);
  // the coefficients of four columns per 16-B shared load (the rows are 16-B aligned, c0 + i % 4 ==
  // 0)
  static_assert(C::kCoefWOff % 16u == 0u && W % 4 == 0, "16-B coefficient loads");
#pragma unroll
  for (int i = 0; i < W; i += 4) {
    const int col = c0 + i;
    const uint4 va = kPre ? pre->pa[i / 4] : lds_128(cfs_s + uint32_t(kCfA * C::kNCol + col) * 4u);
    const uint4 vb = kPre ? pre->pb[i / 4] : lds_128(cfs_s + uint32_t(kCfB * C::kNCol + col) * 4u);
    merge_pair(ac[i], ac[i + 1], pv[i], pv[i + 1], (uint64_t(va.y) << 32) | va.x,
               (uint64_t(vb.y) << 32) | vb.x);
    merge_pair(ac[i + 2], ac[i + 3], pv[i + 2], pv[i + 3], (uint64_t(va.w) << 32) | va.z,
               (uint64_t(vb.w) << 32) | vb.z);
  }
  // the M64 pairs (c0 + 2 k + cb, c0 + 2 k + 2 + cb): consecutive entries (c0 >> 1) + k, + 1 of the
  // parity-cb row
  static_assert(C::kCoefPOff % 8u == 0u, "8-B parity coefficient loads");
  const uint32_t cfp_s = smem_u32(cfp) + uint32_t(cb * 16 + (c0 >> 1)) * 4u;
#pragma unroll
  for (int k = 0; k < H; k += 2) {
    const uint2 va = kPre ? pre->qa[k / 2] : lds_64(cfp_s + uint32_t(kCfA * C::kNCol + k) * 4u);
    const uint2 vb = kPre ? pre->qb[k / 2] : lds_64(cfp_s + uint32_t(kCfB * C::kNCol + k) * 4u);
    merge_pair(ac64[k], ac64[k + 1], pv64[k], pv64[k + 1], (uint64_t(va.y) << 32) | va.x,
               (uint64_t(vb.y) << 32) | vb.x);
  }
  if constexpr (kDirect) {
    // the columns' merge weights W (0 for a dead column) four per 16-B load (M128) and two per
    // 8-B load of the parity rows' W row (M64), as the a / b coefficients
    float wv[W], wv64[H];
#pragma unroll
    for (int i = 0; i < W; i += 4) {
      const uint4 v = lds_128(cfs_s + uint32_t(kCfW * C::kNCol + c0 + i) * 4u);
      wv[i] = __uint_as_float(v.x);
      wv[i + 1] = __uint_as_float(v.y);
      wv[i + 2] = __uint_as_float(v.z);
      wv[i + 3] = __uint_as_float(v.w);
    }
#pragma unroll
    for (int k = 0; k < H; k += 2) {
      const uint2 v = lds_64(cfp_s + uint32_t(kCfW * C::kNCol + k) * 4u);
      wv64[k] = __uint_as_float(v.x);
      wv64[k + 1] = __uint_as_float(v.y);
    }
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const int col = c0 + i;
      // every column's obuf value: obuf holds a row for each of the kHeadsMax head slots
      // (ob_index) and the O image codes only the rows h < heads (oimg_unit / oimg_direct), so the
      // rows past the rank's heads are scratch nobody reads; without a per-column test the 20
      // stores need no branch each
      // O = div.rn(acc, W), 0 for W = 0 (merged_value: the whole-range kernel's division)
      const uint16_t v128 = f32_to_bf16_bits(merged_value(ac[i], wv[i]));
      // the O image values of the direct epilogue: -0 -> +0, a dead column +0 (a dead column, lse =
      // -inf <=> W = 0, gives merged_value 0 without the division)
      ob[C::ob_index(col, d128)] = v128 == 0x8000u ? uint16_t(0) : v128;
    }
#pragma unroll
    for (int k = 0; k < H; ++k) {
      const int col = c0 + 2 * k + cb;
      const uint16_t v64 = f32_to_bf16_bits(merged_value(ac64[k], wv64[k]));
      ob[C::ob_index(col, d64h)] = v64 == 0x8000u ? uint16_t(0) : v64; // as above
    }
  }
}

// G = 1: the token's O image from obuf (WG1, 128 threads). obuf holds the token's bf16 O values,
// -0 as +0 and +0 for a dead column (applied when obuf is written). Coding: unit u = 32 q + lane
// (+ 128) of the 240 = 20 head slots x 12 half groups, 16 consecutive dims per unit (dims 32 dd +
// 16 half .. + 15 of head h, u = 2 (6 h + dd) + half): the two halves of a 32-dim group sit in
// lanes 2 k, 2 k + 1 of one warp, so the group's bf16 amax is the lane's amax of its 16 values and
// one xor shuffle (oimg_store_group's unsigned compare of the |bf16| bits, order-free). The MX
// exponent, the per-element E4M3 codes (cvt e4m3x2 converts each element independently: the bytes
// of oimg_store_group) & the payload mask as one 16-B store; the scale byte by the even lane. Head
// slots the rank does not have get zero codes and scale byte 127. Ends with the WG1 barrier and
// the release arrival on kCntOImage, as merge_segments. One unit u (< 240) of oimg_direct's coding
// (the same arithmetic and stores); every lane of the warp executes it (the pair's xor shuffle),
// u and u ^ 1 in one warp.
template <class C>
__device__ __forceinline__ void oimg_unit(const ItemArgs &a, const Smem<C> &sm, int unit, int u) {
  constexpr int kUnits = ::m3ia::tp7m::region::kOImgHeads * (kVDim / 16); // 240
  const uint32_t ob = smem_u32(sm.obuf());
  const int gi = u >> 1, half = u & 1;
  const int h = gi / 6, d0 = 32 * (gi - 6 * h) + 16 * half;
  const bool has = u < kUnits; // the partner lane has the same value (kUnits is even)
  const bool live = has && h < a.heads;
  uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    const uint32_t src = ob + uint32_t(C::ob_index(h, d0)) * 2u;
    w0 = lds_128(src);
    w1 = lds_128(src + 16u);
  }
  const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  uint32_t amax = 0u;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint32_t lo = w[k] & 0x7fffu, hi = (w[k] >> 16) & 0x7fffu;
    amax = amax > lo ? amax : lo;
    amax = amax > hi ? amax : hi;
  }
  {
    const uint32_t other = __shfl_xor_sync(0xffffffffu, amax, 1);
    amax = amax > other ? amax : other;
  }
  if (!has)
    return;
  int e = 0;
  uint32_t c[4] = {0u, 0u, 0u, 0u};
  if (live) {
    e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
    const float mul = mx_scale_mul(e);
    const uint32_t pm = qmx_payload_mask(e);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t a01 = w[2 * k], a23 = w[2 * k + 1];
      const uint32_t p01 =
          e4m3x2_from_f32(__fmul_rn(bf16_bits_to_f32(uint16_t(a01 & 0xffffu)), mul),
                          __fmul_rn(bf16_bits_to_f32(uint16_t(a01 >> 16)), mul));
      const uint32_t p23 =
          e4m3x2_from_f32(__fmul_rn(bf16_bits_to_f32(uint16_t(a23 & 0xffffu)), mul),
                          __fmul_rn(bf16_bits_to_f32(uint16_t(a23 >> 16)), mul));
      c[k] = (p01 | (p23 << 16)) & pm;
    }
  }
  *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(unit, h, d0)) =
      make_uint4(c[0], c[1], c[2], c[3]);
  if (half == 0)
    a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, h, d0)] = uint8_t(mx_scale_byte(e));
  // the writer's generic image stores to the async proxy (OPROJ's bulk copies) before the caller's
  // consumer barrier and release arrival
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// The CTA's items (static placement k = cta + grid r).
template <class C> __device__ __forceinline__ int cta_items(const ItemArgs &a, int cta, int grid) {
  const int n_items = a.n_tokens * a.G;
  return cta < n_items ? (n_items - 1 - cta) / grid + 1 : 0;
}
template <class C>
__device__ __forceinline__ void oimg_direct(const ItemArgs &a, const Smem<C> &sm, int unit, int q,
                                            int lane) {
  static_assert(C::kOBufOff % 16u == 0u, "obuf rows are read as 16-B vectors");
  constexpr int kUnits = ::m3ia::tp7m::region::kOImgHeads * (kVDim / 16); // 240
  const uint32_t ob = smem_u32(sm.obuf());
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int u = 32 * q + lane + 128 * it;
    const int gi = u >> 1, half = u & 1;
    const int h = gi / 6, d0 = 32 * (gi - 6 * h) + 16 * half;
    const bool has = u < kUnits; // the partner lane has the same value (kUnits is even)
    const bool live = has && h < a.heads;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
    if (live) {
      const uint32_t src = ob + uint32_t(C::ob_index(h, d0)) * 2u;
      w0 = lds_128(src);
      w1 = lds_128(src + 16u);
    }
    const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t amax = 0u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t lo = w[k] & 0x7fffu, hi = (w[k] >> 16) & 0x7fffu;
      amax = amax > lo ? amax : lo;
      amax = amax > hi ? amax : hi;
    }
    {
      const uint32_t other = __shfl_xor_sync(0xffffffffu, amax, 1);
      amax = amax > other ? amax : other;
    }
    if (!has)
      continue;
    int e = 0;
    uint32_t c[4] = {0u, 0u, 0u, 0u};
    if (live) {
      e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
      const float mul = mx_scale_mul(e);
      const uint32_t pm = qmx_payload_mask(e);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t a01 = w[2 * k], a23 = w[2 * k + 1];
        const uint32_t p01 =
            e4m3x2_from_f32(__fmul_rn(bf16_bits_to_f32(uint16_t(a01 & 0xffffu)), mul),
                            __fmul_rn(bf16_bits_to_f32(uint16_t(a01 >> 16)), mul));
        const uint32_t p23 =
            e4m3x2_from_f32(__fmul_rn(bf16_bits_to_f32(uint16_t(a23 & 0xffffu)), mul),
                            __fmul_rn(bf16_bits_to_f32(uint16_t(a23 >> 16)), mul));
        c[k] = (p01 | (p23 << 16)) & pm;
      }
    }
    *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(unit, h, d0)) =
        make_uint4(c[0], c[1], c[2], c[3]);
    if (half == 0)
      a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, h, d0)] = uint8_t(mx_scale_byte(e));
  }
  // each writer's generic image stores to the async proxy (OPROJ's bulk copies) before the barrier
  asm volatile("fence.proxy.async.global;" ::: "memory");
  named_sync(kBarWg1, 128);
  if (q == 0 && lane == 0)
    red_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
}

// =====================================================================================================================
// WG1: merge (warps 4..7; quarter q = warp - 4; dims 32 q + lane (M128) and 128 + 16 q + lane, lane
// < 16 (M64)).
// =====================================================================================================================
// the WG1 warp (quarter) that makes the per-tile finalize for every WG1 warp: warp 5 (q = 1, SM
// sub-partition 1), so that each per-tile single-warp job of the item loop sits on its own
// sub-partition (finalize 1, ItemHdr / mc row 2: WG0 warp kHdrWarp, the MMA issuer 3). The choice
// of warp changes no output.
constexpr int kFinWarpQ = 1;
template <class C>
__device__ void merge_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp, int lane,
                           int cta, int grid) {
  const int q = warp - 4;
  // 128-B swizzle panels: the M128 PV rows are V dims 64..191, the M64 rows V dims 0..63
  const int d128 = 64 + 32 * q + lane;
  // the merge state of column `lane` (M, W); kept by the finalizing WG1 warp (q = kFinWarpQ), the
  // warp that finalizes every column for all WG1 warps (the other warps' copies are unused)
  float Mst = -INFINITY, Wst = 0.f;
  // the item's running accumulator of the thread's dims (d128: ra, d64: rb) for columns
  // 0..15 and 16..23, in registers across the item's tiles (merge_cols; the item's first tile
  // overwrites them); the M64 half by 16x64b: the thread's dim d64h and column parity cb
  // (merge_cols), W / 2 values per chunk
  const int d64h = 16 * q + ((lane >> 2) + 8 * (lane & 1)), cb = (lane >> 1) & 1;
  float ra16[16], rb8[8], ra4[4], rb2[2];
  const int nk = cta_items<C>(a, cta, grid); // the CTA's items
  int r_done = 0;                            // its items whose last tile was merged
#pragma unroll
  for (int i = 0; i < 16; ++i)
    ra16[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    rb8[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ra4[i] = 0.f;
  rb2[0] = 0.f;
  rb2[1] = 0.f;
  // j % kNB and (j / kNB) & 1 as running counters (b5, ph5: the buffer and the phase parity of tile
  // j), as WG0's and the issuer's, instead of a division by kNB per tile: the same values
  uint32_t b5 = 0u, ph5 = 0u;
  for (uint32_t j = 0;;
       ++j, b5 = b5 + 1u == uint32_t(C::kNB) ? 0u : b5 + 1u, ph5 ^= (b5 == 0u ? 1u : 0u)) {
    const int b = int(b5);
    // stats_full(b) (the tile's ItemHdr and column statistics; it follows WG0's p_full arrival)
    mbar_wait(sm.bar(kBStatsFull + b), ph5);
    const ItemHdr hd = *sm.hdr(b);
    if (hd.flags & kEnd)
      break;
    const bool first = (hd.flags & kFirst) != 0, last = (hd.flags & kLast) != 0;
    // the tile's finalize: lane = column. one WG1 warp (q = kFinWarpQ) alone computes all columns
    // into the coefficient rows of the tile's parity (coefw / coefp rows j & 1), then the WG1
    // barrier; every WG1 warp reads them after it. Reuse: the finalizing warp rewrites the rows
    // of parity j & 1 at tile j + 2, after the WG1 barrier of tile j + 1, which every WG1 warp
    // reaches only after its merge of tile j (its last read of those rows).
    const int par = int(j & 1u);
    float *cw = reinterpret_cast<float *>(sm.coefw(par)); // float [4][kNCol]: inv, a, b, W
    if (q == kFinWarpQ) { // WG1 warp 4 + kFinWarpQ
      const float *fs = sm.fin(b);
      const int col = lane;
      // l = the FP32 sum of the tile's unquantized p of the column: the four warps' sums (rows
      // 0..3, word col) added as ((w0 + w1) + w2) + w3
      // the five shared loads of the finalize (the four warps' sums and mc) issued together,
      // unconditionally
      uint32_t fw[4], mcu;
      {
        const uint32_t fs_s = smem_u32(fs);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          asm volatile("ld.shared.b32 %0, [%1];"
                       : "=r"(fw[k])
                       : "r"(fs_s + uint32_t(k * C::kNCol + col) * 4u)
                       : "memory");
        asm volatile("ld.shared.b32 %0, [%1];"
                     : "=r"(mcu)
                     : "r"(fs_s + uint32_t(4 * C::kNCol + col) * 4u)
                     : "memory");
      }
      const float l = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(fw[0]), __uint_as_float(fw[1])),
                                          __uint_as_float(fw[2])),
                                __uint_as_float(fw[3]));
      const float mc = __uint_as_float(mcu);
      // The merge in the max domain of the tile offsets: the running state of a column is M = the
      // largest offset mc of its live tiles so far and W = the sum over them of l_t 2^(mc_t - M);
      // a tile merges with a = 2^(M - Mn), b = 2^(mc - Mn), Mn = max(M, mc): acc = fma(b, O_t,
      // RN(acc a)) (merge_pair; O_t = V^T P_t, the PV MMA's unnormalized values), W = RN(RN(W a)
      // + RN(l b)), and the item's O = div.rn(acc, W). The same quantities as the whole-range
      // kernel's log-sum-exp merge (attn/: lse = mc + log2 l, b' = 2^(lse - Mn) / l = 2^(mc -
      // Mn), W' = the sum of 2^(lse_t - M')) without its per-tile reciprocal and log2 of l: one
      // ex2 stage on the finalize's path instead of three MUFU stages; different roundings (not
      // bitwise its values). Live: mc finite (the column's largest key gives p = 2^0 = 1, so l >=
      // 1); dead: mc = -inf (every key masked: P = 0, l = 0): a = 1, b = 0, the state unchanged.
      // The item's first tile starts from M = -inf, W = 0: a = 2^(-inf) = +0 (live) or 1 (dead),
      // into +0 accumulators. Selects, no branches (lane = column: the cases diverge); the exps
      // of -inf - -inf (NaN) are discarded by them.
      if (first) {
        Mst = -INFINITY;
        Wst = 0.f;
      }
      const float Mn = fmaxf(Mst, mc);
      const float e = tc_exp2(-fabsf(__fsub_rn(Mst, mc)));
      const float fa = Mst == Mn ? 1.f : e;
      const float fb = mc == -INFINITY ? 0.f : (mc == Mn ? 1.f : e);
      Mst = Mn;
      Wst = __fadd_rn(__fmul_rn(Wst, fa), __fmul_rn(l, fb));
      cw[kCfA * C::kNCol + col] = fa;
      cw[kCfB * C::kNCol + col] = fb;
      float *cp = sm.coefp(par); // the parity-split copy for the M64 pairs
      const int pc = (col & 1) * 16 + (col >> 1);
      cp[kCfA * C::kNCol + pc] = fa;
      cp[kCfB * C::kNCol + pc] = fb;
      if (last) {
        // (at the item's last tile only, its only reader) the W row holds W: the last tile's O =
        // div.rn(acc, W), 0 for W = 0 (merge_cols)
        cw[kCfW * C::kNCol + col] = Wst;
        cp[kCfW * C::kNCol + pc] = Wst; // and W (the last tile's M64 values, 8-B pair loads)
      }
    }
    named_sync(kBarWg1, 128); // the finalizing warp's coefficient rows of tile j before every WG1
                              // warp's reads
    const float *cfs = cw;    // the tile's coefficient rows (structure of arrays)
    const float *cfpq = sm.coefp(par); // the tile's parity-split coefficient rows (M64 pairs)
    CoefPre cpre; // the first chunk's coefficients, ahead of the o_full wait (coef_pre_load)
    coef_pre_load<C>(cpre, cfs, cfpq, cb);
    mbar_wait(sm.bar(kBOFull + b), ph5);
    tc_fence_after();
    const uint32_t o128 = tmem_at(tmem + C::tm_o128(b), q, 0u),
                   o64 = tmem_at(tmem + C::tm_o64(b), q, 0u);
    // the last tile's bf16 rows go to obuf and WG1 writes the O image from there (the direct
    // epilogue: G = 1 at every N of the instance, ia_tp7m_item_phase.cuh)
    // the columns of the rank's heads only (< kHeadsMax <= 24): 16 + 8 columns; the accumulator
    // columns past them are never read; every O^T load of the tile (columns 0..15 and 16..19,
    // both halves) before one tcgen05.wait::ld
    float pv16[16], pv8[8], pv4[4], pv2[2];
    tmem_ld_16x64b_x8(o64, pv8); // the M64 half's loads first (the same values)
    tmem_ld_16x64b_x2(o64 + 16u, pv2);
    tmem_ld_x16(o128, pv16);
    tmem_ld_x4(o128 + 16u, pv4);
    tc_ld_wait();
    // one merge path for every tile: the item's first tile has merge
    // coefficient a = 0 (a live column, its merge from M = -inf) or 1 (a dead one) and the
    // running accumulators are +0 there (zero at the loop start and reset after every item's last
    // tile, below), so RN(acc x a) = +0 and fma(bi, o, +0) is the first-tile value bit for bit,
    // with no predicated first-tile f32x2 FMAs on every tile. Columns 16..19 only: the columns
    // from kExpCols = 20 on are past every rank's heads (never output)
    static_assert(kHeadsMax <= 20, "the merge covers columns 0 .. 19");
    // one dispatch on the tile's last flag (warp-uniform: the tile's ItemHdr) into the two
    // merge_cols instances
    if (last) {
      merge_cols<C, 16, true, true>(sm, cfs, cfpq, 0, pv16, pv8, ra16, rb8, d128, d64h, cb, lane,
                                    &cpre);
      merge_cols<C, 4, true>(sm, cfs, cfpq, 16, pv4, pv2, ra4, rb2, d128, d64h, cb, lane);
    } else {
      merge_cols<C, 16, false, true>(sm, cfs, cfpq, 0, pv16, pv8, ra16, rb8, d128, d64h, cb, lane,
                                     &cpre);
      merge_cols<C, 4, false>(sm, cfs, cfpq, 16, pv4, pv2, ra4, rb2, d128, d64h, cb, lane);
    }
    if (last) { // the next item's first tile merges into +0 accumulators
#pragma unroll
      for (int i = 0; i < 16; ++i)
        ra16[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        rb8[i] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ra4[i] = 0.f;
      rb2[0] = 0.f;
      rb2[1] = 0.f;
    }
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBOFree + b));
    if (last) {
      // G = 1: the token's only segment. No segment record is stored (merge_cols: nothing reads it
      // at G = 1) and the token's single kCntPvIn arrival is made (nothing waits on it at G = 1);
      // the O image is written from obuf (-0 as +0; a dead column, lse = -inf, +0), then the WG1
      // barrier and the release arrival on kCntOImage.
      if (r_done == nk - 1) {
        // the CTA's last item: WG0 joins (softmax_loop's end), one unit per thread: units 0 .. 127
        // here
        consumer_sync(); // every WG1 thread stored its part of obuf (WG0 has finished the CTA's
                         // tiles)
        oimg_unit<C>(a, sm, hd.unit, 32 * q + lane);
        consumer_sync(); // every unit of the image stored (WG0's as well)
        if (q == 0 && lane == 0)
          red_release_gpu_add(a.oimg_cnt + hd.unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
      } else {
        named_sync(kBarWg1, 128); // every WG1 thread stored its part of the record and of obuf
        oimg_direct<C>(a, sm, hd.unit, q, lane);
      }
      // then the token's one segment arrival (nothing waits on it at G = 1), after the O-image
      // arrival that the OPROJ gate waits for, made by WG1 warp 7 (q = 3) while warp 4 makes the
      // O-image release, so warp 4 has no second atomic before the next item's merge
      if (q == 3 && lane == 0) // the token's one segment arrival (the arrival count; no record
                               // precedes it at G = 1)
        red_relaxed_gpu_add(a.seg_cnt + hd.unit, 1u); // nothing reads the word at G = 1: relaxed
      ++r_done;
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
                         int grid, int tid, const tp7m_plan::PlanPre *pre = nullptr,
                         bool prefill = false) {
  const Smem<C> sm{smem, ring};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < 4)
    softmax_loop<C>(a, sm, tmem, warp, lane, cta, grid);
  else if (warp < 8)
    merge_loop<C>(a, sm, tmem, warp, lane, cta, grid);
  else if (warp < 11) { // pre: the early plans (wide calls); kPre = false: the plan path
                        // without them, or (prefill) with the big pass's early plans
    // already in the plan buffers (plan_selections skipped when all were made)
    if (pre != nullptr)
      producer_loop<C, true>(a, sm, cta, grid, tid - 256, pre);
    else
      producer_loop<C, false>(a, sm, cta, grid, tid - 256, nullptr,
                              prefill); // prefill: the big pass's early plans
  } else {
    // warp 11: the selection ACK (lane 0), then the converged issuer. The ACK waits only for the
    // producers' plans (kBPlanDone, arrived before their first tile), which the first tile needs as
    // well. (Warp 11 has no QKFIN task, so the ACK does not wait behind the CTA's QKFIN tasks.)
    if (lane == 0)
      ack_lane<C>(a, sm, cta, grid);
    __syncwarp();
    issuer_loop<C>(sm, tmem, lane);
  }
  __syncwarp();
}
// The setup before the phase (item_setup): the barriers, the Q^T padding rows (zero), then a CTA
// barrier by the caller. Barrier i of the item set, initialized by thread i (every one of the
// kBCount slots is a barrier of the layer configuration: item_setup's static_assert), with its
// count.
template <class C> __device__ __forceinline__ void init_item_bar_i(const Smem<C> &sm, int i) {
  uint32_t count = 0u;
  if (i < kBPanelEmpty)
    count = i < C::kPanelSlots ? uint32_t(kProdThreads) : 0u;
  else if (i < kBQFull) // info_free(s)
    count = i - kBPanelEmpty < C::kPanelSlots ? kInfoFreeArrivals : 0u;
  else if (i < kBQEmpty)
    count = uint32_t(kProdThreads);
  else if (i < kBSFull)
    count = 1u;
  else if (i < kBPlanDone) {
    const int kind = (i - kBSFull) / kNBMax, b = (i - kBSFull) % kNBMax;
    if (b < C::kNB)
      count = kind == 1 || kind == 2 || kind == 4
                  ? 4u
                  : 1u; // s_free / p_full / o_free: 4; s_full / o_full: 1
  } else if (i == kBPlanDone)
    count = uint32_t(kProdThreads);
  else if (i < kBPanelHi) {
    if (i - kBStatsFull < C::kNB) // stats_full(b): lane 0 of each WG0 warp
      count = 4u;
  } else if (i - kBPanelHi <
             C::kPanelSlots) // panel_hi(s): every producer thread (as panel_full) + tx
    count = uint32_t(kProdThreads);
  if (count != 0u)
    mbar_init(sm.bar(i), count);
}
// The thread set of the setup: thread `tid` of `nthreads` (the CTA's kBlock threads, or the 128
// producer threads of phase_qkfin_item); the same stores, barrier initializations and fences
// whatever the set.
template <class C> __device__ void item_setup(uint8_t *smem, int tid, int nthreads = kBlock) {
  const Smem<C> sm{smem, nullptr};
  // the kBCount item barriers initialized in parallel (thread i: barrier i); each initializing
  // thread fences its inits (mbar_fence_init below), the caller's barrier follows (producer_sync,
  // then the kBarSetup arrival that the consumers sync on, phase_qkfin_item)
  static_assert(C::kPanelSlots == kPanelSlotsMax && C::kNB == kNBMax && kBCount <= kBlock,
                "every item barrier slot is used (the phase end invalidates all kBCount)");
  if (tid < kBCount)
    init_item_bar_i<C>(sm, tid);
  // every row of every Q^T buffer zero: the item loads overwrite the valid rows, the padding rows
  // stay zero
  for (int q = 0; q < C::kNQ; ++q) {
    uint8_t *qt = smem + C::kQtOff + uint32_t(q) * C::kQtBytes;
    for (int idx = tid; idx < C::kNCol * 16; idx += nthreads) {
      const int row = idx >> 4, c16 = idx & 15;
      *reinterpret_cast<uint4 *>(qt + qt_off(row, C::kNCol, c16)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // the constant columns 20..31 (past kExpCols) of the softmax's max rows, written once per phase
  // (the per-tile stores cover columns 0..19 only): both tile parities (-inf); the caller's
  // barrier orders them
  float *red0 =
      reinterpret_cast<float *>(smem + C::kRedOff); // red(0, 0), red(0, 1): [2][4 warps][32]
  for (int i = tid; i < 2 * 4 * (32 - kExpCols); i += nthreads)
    red0[(i / (32 - kExpCols)) * 32 + kExpCols + i % (32 - kExpCols)] = -INFINITY;
  if (tid < kBCount)
    mbar_fence_init();
  fence_proxy_async_smem();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
