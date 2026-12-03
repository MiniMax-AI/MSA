#pragma once
// Transposed attention item of the multi-request TP7 attention (token item, CfgTLayer): columns =
// the heads of one token (16 main and up to 4 tail heads, 32 with zero rows); tiles = consecutive 8
// entries of the token's selection list, in list order (plan_selection), as the whole-range kernel.
// Per tile of 128 keys (8 blocks of 16 rows):
//   S^T [key 128][col N] = K . Q^T tcgen05.mma kind::f8f6f4 (E4M3, FP32), M128 x N24 x K256 (8 K32
//                                      steps; N = the 20 head columns rounded up to 8); A = the K
//                                      panel (two 128-B swizzled regions, K-row bytes 0..127 and
//                                      128..255; history / padding entries as TMA map 1 boxes, an
//                                      entry with rows at or past the history, or every entry when
//                                      map 1 is invalid, by block-wise cp.async plus K8 injection),
//                                      B = Q^T (K-major, 128-B swizzle)
//   softmax per column: m = max over the valid keys (selection, causal: key position <= past + j),
//                      mc = RN(m c), p = ex2.approx.ftz.f32 of RN(RN(S c) - mc), P = E4M3(p) from
//                      the FP32 p, the column sum l = the FP32 sum of p in the whole-range kernel's
//                      tree (xsum_l16 / xsum20_rest over each warp's 32 keys, then ((w0 + w1) + w2)
//                      + w3 over the four warps; softmax_loop, merge_loop): the whole-range
//                      kernel's softmax arithmetic; a column without a valid key has mc = -inf (a
//                      dead tile)
//   O^T [dim][col] = V^T . P^T 128-B panel: dims 64..191 one M128 MMA, dims 0..63 one M64 MMA
//                                      (Layout F, lanes 0..15 of each quarter); 4 K32 steps; A =
//                                      the panel's value columns (MN-major, 128-B swizzle), B = P^T
//                                      (MN-major, 32-B swizzle)
// Merge, per column, in tile order: the max-based state of the unnormalized tiles, M = max of the
//   tiles' mc, W = sum of l 2^(mc - M) (W = RN(RN(W a) + RN(l b)), merge_loop's coefficient warp),
//   acc = the FP32 sum of the tiles' O^T (no per-tile 1 / l and no per-tile bf16 rounding),
//   rescaled by a = 2^(M - Mn) and b = 2^(mc - Mn) (WG1, registers); a dead tile leaves the state.
//   The item's result: O = div.rn(acc, W) (the IEEE quotient per value, the whole-range kernel's
//   merged_value; 0 if W = 0), lse = RN(M + log2f(W))
//   (-inf if W = 0); G = 1: the O image codes bf16(O). G = 2: the two segment records merge in
//   segment order with merge_step's coefficients (a = ex2(M - Mn), b = ex2(lse - Mn), each 1 at the
//   maximum; W = RN(RN(W a) + b), acc = fma(b, o, RN(acc a))) over the records' widened BF16 O,
//   then bf16(div.rn(acc, W)), the final bf16 rounding (seg_merge_item). So the merge tree depends
//   on the partition and G only, never on placement or arrival order. G <= 2 for every call of this
//   instance (kLayerSegMax).
// Roles (384 threads): warps 0..3 = WG0 (softmax: lane = key, warp = key quarter); warps 4..7 = WG1
// (merge: lane = dim, warp = dim quarter; the running accumulator in registers); warps 8..10 = the
// producer group (96 threads: plan, Q^T loads, panel gathers, K8 injection); warp 11 = the MMA
// issuer (the whole warp, converged, one elect.sync lane issues). A warp that executes
// .sync.aligned tcgen05 instructions never holds a single-thread loop at the same time.
//
// Pipelines (phases derived from counts, every waiter at most one phase behind):
//   panel_full[s] / panel_empty[s]   producer -> issuer (WG0 takes the tile info from the item's
//                                    plan) / two arrivals per use of the slot: the commit after the
//                                    tile's PV (the slot's MMA release) and the issuer's TileInfo
//                                    release arrival after its p_ready wait of the tile; the
//                                    producer waits only this per-slot barrier (wait_slot_free;
//                                    five slots over four S / P / O buffers)
//   q_full[q] / q_empty[q]           producer -> issuer / issuer commit after the item's last QK
//   s_full[b]                        issuer commit after QK (no s_free: QK(j)'s S^T reuse follows
//                                    the issuer's p_ready(j - kNB) wait, issue_pv)
//   p_ready[b] / p_full[b]           WG0 -> issuer (P^T written and fenced) / WG0 -> WG1 (the
//                                    column sums and mc, from which WG1 warp 4 + kCoefQ forms the
//                                    merge coefficients; WG1 derives the tile's header from the
//                                    plan)
//   o_full[b] / o_free[b]            issuer commit after PV / WG1 after its O^T loads
// WG0 writes buffer b of tile j only after o_free of tile j - kNB, so P^T and the coefficients are
// never overwritten under a reader.
//
// Named barriers: 3 = WG0 (128 threads), 4 = WG1 (128), 5 = producer group (96).
//
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list
//              (plan_selection); logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T; at G <= 2 the main heads' rows are stored by the CTA's own consumer
//              warps in QKFIN (their q_full arrivals after named barrier 7) and only the tail
//              heads' records are polled;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    G = 2: every item writes its result as segment record g, tagged 16-B records of
//              the BF16 O and FP32 lse in the kPvIn slots g and g + 2 of the head's arena (main
//              heads in the main arena, tail heads h - 16 in the tail arena), each chunk's last
//              record published with a release (seg_chunk_rec, seg_chunk_store; tag =
//              nonfinite_tag(the head's arena epoch) and a check word, seg_check), stored only by
//              the CTA that does not merge; the arrival a relaxed atomic by producer thread 32
//              after the item's last gather (producer_loop); the last of the two arrivals on the
//              token's kCntPvIn word merges the other segment's record with its own result in
//              segment order by all 12 warps after the roles (seg_record_deferred; an empty
//              segment's record and arrival by its producer group, producer_loop, its merge when
//              last as kind 4; seg_merge_item) and writes the token's O image (all 20 head slots:
//              the heads past the rank's as zero codes with scale byte 127), then one release
//              arrival on kCntOImage word tok / kOprojGroupTokens. G = 1: no segment record is
//              written; the item's own result goes straight into the O image (merge_direct, the
//              one-record merge in closed form of bf16(div.rn(acc, W))), then the kCntOImage
//              arrival and the token's one kPvIn arrival; an item without tiles makes its kPvIn
//              arrival and writes the empty O image (empty_item_oimg, producer_loop);
//   ACK        every CTA arrives once on the rank's panel barrier after its last selection read
//              (its failed claim); the last of the kGrid arrivals releases ACK = the slot epoch to
//              rank0 (system scope).
// Arithmetic: the whole-range kernel's p, P and column sums l (above), the max-based merge over the
// unnormalized tiles and that kernel's quotient above, with that kernel's flush-to-zero ex2 of the
// merge coefficients (ia_tc_common.cuh tc_exp2).
// K partitions of the instance's projections (8 K32 steps per 256-wide page; every partial is the
// FP32 tensor-core accumulator, the partials added in FP32):
//   PROJ main (Q heads and the K head, 28 pages): four K splits of 7 pages (56 K32 steps each) at
//     every N = 72 .. 128 (ia_tp7m_proj.cuh unit_at, ug::qk_main_unit: the whole-range kernel's
//     splits); the four partials summed in split order ((s0 + s1) + s2) + s3 (ia_tp7m_qkfin.cuh);
//   PROJ tail (tail heads, 28 pages): 14 K splits of 2 pages (16 K32 steps) at every N, summed in
//     split order;
//   OPROJ (the O image's 15 pages, one token group at every N = 72 .. 128): per (tile, rank) the K
//     halves kh0 / kh1 = 9 / 6 pages for an even tile, 10 / 5 for an odd one and 11 / 4 for the
//     rank's long-split tiles 7 r .. 7 r + 6 (ia_tp7m_oproj.cuh oproj_kh0_pages); the kh0 unit in
//     two chains, pages 0 .. 7 (64 K32 steps) and 8 .. kh0 - 1 (8 / 16 / 24), the kh1 unit one
//     (48 / 40 / 32); v = RN(RN(acc_kh0 + accx_kh0) + acc_kh1): no chain longer than the
//     whole-range kernel's 64 K32 steps (its 8 / 7 pages, 64 / 56).
// Relation to the whole-range kernel (csrc/attn): this copy keeps its softmax probabilities and
// their column sums, its exponential instruction and the RN(x - M) form of its arguments, its final
// division and the RMS-norm statistics of the layer input and of the Q / K head rows. Inside the
// GPU every partial sum is FP32, and no accumulation chain is longer than the whole-range kernel's.
// The copy differs only where its Differences line says. Those differences are mathematically equal
// forms, so the whole-range kernel is this copy's reference within them, not a bitwise one.
// Differences: the tiles' unnormalized PV sums are merged in the tile-maximum frame, with no
// per-tile reciprocal or logarithm, where the whole-range kernel normalizes each tile
// (RN(O^T rcp.rn(l))) and merges in the log-sum-exp frame; the output projection's first K half is
// 9, 10 or 11 pages (even tiles, odd tiles, tiles 7r .. 7r + 6 on rank r), pages 0..7 in one
// accumulator and the rest in a second; the second half is 6, 5 or 4 pages.

#include "ia_m3_quant.cuh"
#include "ia_tc_common.cuh"
#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"
// A branch taken once per item (its first / last tile, the end marker) inside the per-tile loops:
// __builtin_expect(false) lets the compiler lay the per-tile path out contiguously (code layout
// only; no value changes)
#define IA_COLD(c) __builtin_expect(!!(c), 0)

namespace m3ia {
namespace attn {
namespace tp7m {

constexpr int kLayerHeadsMax = 20; // (active_heads 0 .. 4 tail heads) the layer's Q8 loads and Q^T
                                   // rows cover every head the ABI allows
constexpr int kTokPerReq = 8;      // tokens of a request
constexpr int kBlockRows = 16;     // keys of a block
constexpr int kTileBlocks = 8;     // blocks of a tile
constexpr int kTileKeys = kTileBlocks * kBlockRows; // 128
constexpr int kSelMax = 128;                        // selection entries of a token
constexpr int kTokTilesMax = kSelMax / kTileBlocks; // 16
constexpr int kKDim = 256;
constexpr int kVDim = 192;
constexpr int kProdThreads = 96;
constexpr int kBarWg0 = 3, kBarWg1 = 4, kBarProd = 5;
// G <= 2: the first item's main-head Q^T rows, written by the CTA's own consumer warps in
// QKFIN (ia_tp7m_qkfin.cuh phase_qkfin, local tasks, each lane's stores fenced to the async proxy),
// reach the issuer through the 8 consumer warps' own arrivals on q_full of Q^T buffer 0
// (phase_item_qfull_arrive, after named barrier 7, which follows the item barriers'
// initialization); q_full then counts kProdThreads + kConsumerWarps arrivals at G <= 2
// (item_bar_count).

// ---- panel (TMA map 1: box 128 B x 16 rows, 128-B swizzle): 128 key rows of 256 B in two 128-B
//   column regions [128 rows][128 B] (K-row bytes 0..127, 128..255), chunk c of row R at
//   c ^ (R & 7)
static_assert(kProdThreads % 32 == 0 && kBlockRows % 2 == 0,
              "the block-wise gather: whole producer warps, row pairs");
constexpr uint32_t kRegion128Bytes = uint32_t(kTileKeys) * 128u; // 16,384
constexpr uint32_t kPanelBytes = 2u * kRegion128Bytes;           // 32,768
__host__ __device__ constexpr uint32_t panel_off128(int R, int c16) {
  return uint32_t(c16 >> 3) * kRegion128Bytes + uint32_t(R) * 128u +
         uint32_t(((c16 & 7) ^ (R & 7)) << 4);
}
// The MMAs' shared memory descriptors (start, LBO, SBO, fixed 0b001 at bits 46-48, swizzle mode):
// QK A = the panel K-major, 128-B swizzle (SBO = 8 rows x 128 B), K32 step k at region k >> 2,
// + 32 B (k & 3); QK B = Q^T [kblk 2][nrow][128 B] K-major, 128-B swizzle (chunk c of row r at
// c ^ (r & 7)), step k at + (k >> 2) nrow 128 + (k & 3) 32; PV A = the value columns MN-major,
// 128-B swizzle (LBO = the region stride, SBO = 8 keys x 128 B): dims 64..191 = region 1 (one
// 128-dim atom, M128), dims 0..63 = region 0 + 64 B (M64), step k (keys 32 k ..) at + 4,096 k;
// PV B = P^T [col block][key 128][32 B] MN-major, 32-B swizzle (chunk c of key row k at
// c ^ ((k >> 2) & 1); LBO = the 4,096-B stride between 32-column blocks, SBO = 8 keys x 32 B),
// step k at + 1,024 k.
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
// The issuer loop runs on the whole (converged) warp 11; the MMAs and their commits are issued by
// the lane that elect.sync elects from the full mask (the same lane every time: the warp is
// converged at each of them), so the commits track exactly that lane's MMAs: qk8_elect_d and
// pv8_elect_lo below.
__device__ __forceinline__ void tc_commit_elect(uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar_s)
      : "memory");
}
// The QK / PV MMAs step through K by adding the K-step offsets (A + 1,024 (k >> 2) + 2 (k & 3),
// B + 256 (k >> 2) + 2 (k & 3) for QK; A + 256 k, B + 64 k for PV, 16-B units) to the descriptors'
// low words only: every descriptor here addresses shared memory below 2^18, so the 14-bit address
// field (low word, 16-B units) never carries into the high word, a constant of the descriptor kind
// (kDescHi128: SBO 1,024, version 1, 128-B swizzle; kDescHiP: SBO 256, version 1, 32-B swizzle).
constexpr uint32_t kDescHi128 = (1024u >> 4) | (1u << 14) | (2u << 29);
constexpr uint32_t kDescHiP = (256u >> 4) | (1u << 14) | (6u << 29);
__device__ __forceinline__ uint32_t sdesc_lo(uint32_t addr, uint32_t lbo) {
  return ((addr & 0x3FFFFu) >> 4) | (((lbo >> 4) & 0x3FFFu) << 16);
}
// qk8_elect_d / pv8_elect_lo: the QK / PV MMAs on descriptors the caller formed ahead of its waits
// (issuer_loop's issue_qk / issue_pv), so that after the wait only the MMAs issue: QK takes the
// full 64-bit descriptors, PV the low words (paired here with the high words, passed as
// immediates: fewer uniform registers live across its wait).
__device__ __forceinline__ void qk8_elect_d(uint32_t d, const uint64_t (&a)[8],
                                            const uint64_t (&b)[8], uint32_t idesc,
                                            uint32_t full_bar) {
  // operands: %0 d, %1 .. %8 a[0..7], %9 .. %16 b[0..7] (64-bit descriptors: the low words above
  // with the kind's constant high word kDescHi128), %17 idesc, %18 the S-full barrier: the elected
  // lane's commit of the eight MMAs on it follows them in the same block (one elect.sync for both,
  // as tc_commit_elect's own)
  asm volatile(
      "{\n\t.reg .pred e, f, t;\n\t"
      "setp.ne.b32 f, 0, 0;\n\tsetp.eq.b32 t, 0, 0;\n\t"
      "elect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %9, %17, f;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %2, %10, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %3, %11, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %4, %12, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %5, %13, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %6, %14, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %7, %15, %17, t;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %8, %16, %17, t;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%18];\n\t}" ::"r"(
          d),
      "l"(a[0]), "l"(a[1]), "l"(a[2]), "l"(a[3]), "l"(a[4]), "l"(a[5]), "l"(a[6]), "l"(a[7]),
      "l"(b[0]), "l"(b[1]), "l"(b[2]), "l"(b[3]), "l"(b[4]), "l"(b[5]), "l"(b[6]), "l"(b[7]),
      "r"(idesc), "r"(full_bar)
      : "memory");
}
__device__ __forceinline__ void pv8_elect_lo(uint32_t d128, uint32_t d64, const uint32_t (&a)[4],
                                             const uint32_t (&c)[4], const uint32_t (&b)[4],
                                             uint32_t id128, uint32_t id64) {
  // operands: %0 d128, %1 d64, %2 .. %5 a[0..3], %6 .. %9 c[0..3], %10 .. %13 b[0..3], %14 id128,
  // %15 id64, %16 / %17 the high words (128-B swizzle V^T, 32-B swizzle P^T)
  asm volatile("{\n\t.reg .pred e, f, t;\n\t.reg .b64 a, c, b;\n\t"
               "setp.ne.b32 f, 0, 0;\n\tsetp.eq.b32 t, 0, 0;\n\t"
               "elect.sync _|e, 0xffffffff;\n\t"
               "mov.b64 a, {%2, %16};\n\tmov.b64 c, {%6, %16};\n\tmov.b64 b, {%10, %17};\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %14, f;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], c, b, %15, f;\n\t"
               "mov.b64 a, {%3, %16};\n\tmov.b64 c, {%7, %16};\n\tmov.b64 b, {%11, %17};\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %14, t;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], c, b, %15, t;\n\t"
               "mov.b64 a, {%4, %16};\n\tmov.b64 c, {%8, %16};\n\tmov.b64 b, {%12, %17};\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %14, t;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], c, b, %15, t;\n\t"
               "mov.b64 a, {%5, %16};\n\tmov.b64 c, {%9, %16};\n\tmov.b64 b, {%13, %17};\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %14, t;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%1], c, b, %15, t;\n\t}" ::"r"(d128),
               "r"(d64), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(c[0]), "r"(c[1]),
               "r"(c[2]), "r"(c[3]), "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]), "r"(id128),
               "r"(id64), "n"(kDescHi128), "n"(kDescHiP)
               : "memory");
}
// The largest item segment count G of the instance's calls (item_segments at its smallest N: 2 for
// N >= 72): the epilogues of merge_loop / item_merge_deferred cover G = 1 and G = 2 only
constexpr int kLayerSegMax = ::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMin);
static_assert(kLayerSegMax >= 1 && kLayerSegMax <= 8, "item segments of the instance");
constexpr int kNBMax = 4;         // S / P / O pipeline buffers at most (barrier slots per kind)
constexpr int kPanelSlotsMax = 5; // panel slots at most (barrier slots of panel_full / panel_empty)
// ---- item configuration ----
// kNCol columns, kNB pipeline buffers, kNQ Q^T buffers, kPanelSlots panels in flight (ring slots
// 0..3 and the op scratch slot at kExtraPanelOff). The template arguments spell the one
// configuration of the layer kernel (CfgTLayer).
template <int kNCol_, int kNB_, bool kSharedSO_, int kNQ_, int kPanelSlots_, bool kUnion_,
          bool kLayer_ = false>
struct ItemCfg {
  static_assert(kNCol_ == 32 && kNB_ == 4 && !kSharedSO_ && kNQ_ == 1 && kPanelSlots_ == 5 &&
                    !kUnion_ && kLayer_,
                "the layer kernel's item configuration: 32 columns, four buffers, one Q^T buffer, "
                "five panel slots (the four ring slots and one op scratch slot)");
  static constexpr int kNCol = kNCol_, kNB = kNB_, kNQ = kNQ_, kPanelSlots = kPanelSlots_;
  static constexpr int kChunks = kNCol / 32;
  static_assert(kNB <= kNBMax && kPanelSlots <= kPanelSlotsMax, "item barrier slots");
  static constexpr int kRingPanels = 4; // panel slots in the ring (slot 4: the op scratch)
  // tensor memory columns
  static constexpr uint32_t kTmS0 = 0;
  // O^T: the M128 half (dims 64..191 of the 128-B panel), then the M64 half (dims 0..63)
  static constexpr uint32_t kTmO1280 = uint32_t(kNB * kNCol);           // O^T M128 half, buffer 0
  static constexpr uint32_t kTmO640 = kTmO1280 + uint32_t(kNB * kNCol); // O^T M64 half
  // [kTmAcc128, kTmEnd): reserved columns (the running accumulator lives in WG1's registers)
  static constexpr uint32_t kTmAcc128 = kTmO640 + uint32_t(kNB * kNCol);
  static constexpr uint32_t kTmAcc64 = kTmAcc128 + uint32_t(kNCol);
  static constexpr uint32_t kTmEnd = kTmAcc64 + uint32_t(kNCol);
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
  static constexpr uint32_t kRedOff =
      kPtOff + uint32_t(kNB) * kPtBytes; // float [2][2][4][32]: maxima by tile parity, red(0, 1) mc
  static constexpr uint32_t kCoefOff =
      kRedOff + 2048u; // per buffer: float [4][20] column sums, mc at float [80 + col]
  // [kLseOff, kInfoOff): bytes no role of the item uses (the offsets below keep their values)
  static constexpr uint32_t kLseOff = kCoefOff + uint32_t(kNB * kNCol) * 16u;
  static constexpr uint32_t kHdrOff = kLseOff + uint32_t(kNB * kNCol) * 4u;
  static constexpr uint32_t kStateOff = kHdrOff + uint32_t(kNB) * 32u;
  static constexpr uint32_t kInfoOff = kStateOff + uint32_t(kNCol) * 8u; // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  // [kBarOff, kScratchEnd0): bytes no role of the item uses (the barriers and the plan lie above
  // the unit engine's op scratch, kItemBarOff / kPrePlanOff)
  static constexpr uint32_t kBarOff = kFlagOff + 64u;
  static constexpr uint32_t kPlanOff = kBarOff + 512u;
  static constexpr uint32_t kPlanBytes = uint32_t(kSelMax) * 12u;
  static constexpr uint32_t kScratchEnd0 = kPlanOff + kPlanBytes;
  // the tile's coefficients in column-pair order, kNCol float4 per buffer (WG1's merge_loop: pair p
  // at float4 p = {a, a', b, b'} of columns 2 p, 2 p + 1), so that WG1 reads each pair as one
  // aligned 16-B word
  static constexpr uint32_t kCfpOff = (kScratchEnd0 + 15u) & ~15u;
  static constexpr uint32_t kCfpBytes = uint32_t(kNB) * uint32_t(kNCol) * 16u;
  // and in the order of WG1's 16x64b dims (the M64 half: dims 0..63 of the 128-B panel; a thread
  // holds the columns 2 r + cp): kNCol float4 per buffer, entry (k, cp) at float4 2 k + cp =
  // {a, a', b, b'} of columns 4 k + cp, 4 k + 2 + cp
  static constexpr uint32_t kCfqOff = kCfpOff + kCfpBytes;
  static constexpr uint32_t kCfqBytes = kCfpBytes;
  // G <= 2: the item's FP32 accumulator acc [20][192] and its W [kNCol] staged for merge_direct
  // (G = 1) and seg_record_deferred (G = 2), the columns' lse [kNCol] at G = 2 only (G = 1 forms no
  // lse)
  static constexpr uint32_t kStageOff = (kCfqOff + kCfqBytes + 1023u) & ~1023u;
  static constexpr uint32_t kStageBytes = 20u * 192u * 4u + 2u * uint32_t(kNCol) * 4u;
  static constexpr uint32_t kScratchEnd = kStageOff + kStageBytes;
  // panel slot 4 in the op scratch (1-KiB aligned for the 128-B swizzle), above the item's map and
  // below the item plan (ITEM only: the later phases reuse these bytes after the phase boundary)
  static constexpr uint32_t kExtraPanelOff = (kScratchEnd + 1023u) & ~1023u;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes,
                "item op scratch fits the 92 KiB op scratch");
  // the item's plan (block row addresses, block ids) and its words live above the unit engine's op
  // scratch (unit_geom::kScratchEnd), so that the producer warps can plan the CTA's first item
  // during PROJ (whose units use the op scratch below kScratchEnd only) and gather its first tiles
  // during QKFIN (whose only shared memory use, at G <= 2, is the item's Q^T buffer at kQtOff)
  static constexpr uint32_t kPrePlanOff = uint32_t(unit_geom::kScratchEnd);
  static constexpr uint32_t kPreWordsOff = kPrePlanOff + uint32_t(kSelMax) * 12u; // int [8]
  // the plan's per-tile words (int [kTokTilesMax]: the entries gathered by TMA (bits 0..7), the
  // tile has generic writes (bit 8), the tile holds a step row (bit 9)) and per-entry TMA rows of
  // map 1 (int [kSelMax]), plan_selection
  static constexpr uint32_t kTileWordsOff = kPreWordsOff + 32u;
  static constexpr uint32_t kTmaRowOff = kTileWordsOff + uint32_t(kTokTilesMax) * 4u;
  static_assert(kTmaRowOff + uint32_t(kSelMax) * 4u <= kOpScratchBytes &&
                    kPrePlanOff >= kScratchEnd && kPrePlanOff % 8u == 0,
                "the item's plan above the item's and the unit engine's op scratch");
  // the item barriers above the plan's TMA rows (the op scratch no earlier phase uses: the unit
  // engine's ends at unit_geom::kScratchEnd = kPrePlanOff), so the producer group initializes them
  // during PROJ, right after its item plan, before named barrier 6
  static constexpr uint32_t kItemBarOff = kTmaRowOff + uint32_t(kSelMax) * 4u;
  static_assert(kItemBarOff % 8u == 0 && kItemBarOff + 512u <= kOpScratchBytes,
                "the item's barriers above its plan");
  static_assert(kExtraPanelOff + kPanelBytes <= kPrePlanOff && kExtraPanelOff % 1024u == 0,
                "the fifth panel slot fits the op scratch between the item's map and the plan");
};
// The token item of the layer kernel: panels in five slots (the four ring slots and one op scratch
// slot at kExtraPanelOff), 4 S/P/O buffers, one Q^T buffer (a CTA runs at most one item in this
// instance: ia_tp7m_item_phase.cuh). Each panel slot is released by its own panel_empty barrier
// (the PV's second commit + the issuer's TileInfo release); scheduling only, bitwise the same
// results for any slot count (the same tiles, MMAs and merge order; only the slot a tile uses and
// when its gather is issued change).
using CfgTLayer = ItemCfg<32, 4, false, 1, 5, false, true>;

// barrier indices (8 B each at kItemBarOff, above the plan)
// (the S / P / O pipeline barriers: kNBMax per kind, buffer b at + b)
constexpr int kBPanelFull = 0, kBPanelEmpty = kPanelSlotsMax, kBQFull = 2 * kPanelSlotsMax,
              kBQEmpty = kBQFull + 2, kBSFull = kBQEmpty + 2, kBSFree = kBSFull + kNBMax,
              kBPFull = kBSFree + kNBMax, kBOFull = kBPFull + kNBMax, kBOFree = kBOFull + kNBMax,
              kBPReady = kBOFree + kNBMax, kBCount = kBPReady + kNBMax;
static_assert(kBCount * 8 <= 512, "the item barriers fit their 512 B at kItemBarOff");
// kBPReady[b]: WG0 -> issuer, P^T of buffer b written and fenced (one arrival per WG0 warp, right
// after its P^T stores): the PV MMAs need nothing else of WG0 (the column sums and mc of p_full are
// WG1's).

struct TileInfo { // 128 B per panel slot: producer warp 8's lane 0 stores only the flags word
                  // (not at G = 2; a TMA-only tile: before the __syncwarp that precedes its
                  // arrival), which no thread reads: the issuer forms the flags from the plan
                  // (issue_qk), WG0 and WG1 take a tile's block ids and item fields from the
                  // item's plan; the issuer's explicit panel_empty arrival (issue_pv) releases the
                  // slot
  int past;       // the request's past
  int tok;        // token within the request (0..7)
  int flags;      // bit 0 first tile of the item, bit 1 last tile, bit 2 end of the CTA's work
  int unit;       // token index
  int g;          // segment
  int qb;         // Q^T buffer
  int req;        // request index
  int pad;        // (the flag bit kPadFlag carries it)
  int blk[kTileBlocks];       // logical block ids (-1: padding)
  uint32_t mask[kTileBlocks]; // 1 for every block
  int pad2[8];
};
static_assert(sizeof(TileInfo) == 128, "tile info");
struct ItemHdr { // a tile's header (merge_loop forms it from the item's plan)
  int flags, unit, g, req, tok, pad[3];
};
constexpr int kFirst = 1, kLast = 2, kEnd = 4;
// TileInfo flags bit 3 (kPadFlag) = the panel has generic-proxy writes; the issuer forms the same
// flags from the plan (issue_qk) and WG0 and WG1 derive theirs from the plan, so no thread reads
// this bit from the TileInfo word
constexpr int kPadFlag = 8;

// ---- inputs and outputs (item_args, ia_tp7m_item_phase.cuh) ----
struct ItemArgs {
  int n_tokens, heads, G;
  uint32_t use;    // call count of these counters (targets = arrivals per call x use)
  float c;         // RN(scale log2 e)
  const int *past; // [B]
  const int *btab; // [B][bt_pitch] physical page per 32 blocks
  int bt_pitch;
  const uint8_t *kpool;  // [pages][32 blocks][16 rows][256 B]
  const uint8_t *zero16; // 16 readable bytes (address operand of zero-filled copies)
  uint32_t *seg_cnt;     // [N] the tokens' kCntPvIn words
  uint32_t *ticket;      // item claims
  // ---- the layer's records (see the file header) ----
  const int *req_id;         // [B] block-table row of request slot b (null: b)
  const uint8_t *arena_main; // main IA arena: selection, Q8 (main heads), K8 records
  // the PROJ words of pass 0 (main arena: heads 0..16; tail arena: the tail heads) and their
  // targets, for the xq image discard at the end of the producer loop
  const uint32_t *proj_main_words, *proj_tail_words;
  uint32_t proj_main_target, proj_tail_target;
  int tail_heads;
  const uint8_t *arena_tail;  // tail IA arena: Q8 records of the tail heads
  uint8_t *pv_main;           // main IA arena: segment records of the main heads, the O image
  uint8_t *pv_tail;           // tail IA arena: segment records of the tail heads
  uint32_t *oimg_cnt;         // kCntOImage words of the main arena's counter set B
  uint32_t *panel_barrier;    // the rank's panel barrier word of the slot
  uint32_t *selection_ack;    // rank0's ACK word of this rank (null: none)
  uint32_t epoch, tail_epoch; // the slot epochs of the main / tail arena
  int head_base;              // 16 rank: the rank's first global head
  // K-panel gather: the K pool tensor map 1 (128-B swizzle, box 128 B x 16 rows;
  // MegaArgs::k_tmap[1], a __grid_constant__ parameter), the pool's row count (rows from there load
  // zeros), whether map 1 is valid
  const void *ktmap;
  int k_pool_rows;
  int use_tma;
};

// ---- shared memory views ----
template <class C> struct Smem {
  uint8_t *base; // op scratch
  uint8_t *ring; // ring (panel slots 0..3)
  __device__ uint32_t panel_s(int slot) const {
    return slot < C::kRingPanels ? smem_u32(ring) + uint32_t(slot) * kRingSlotBytes
                                 : smem_u32(base + C::kExtraPanelOff);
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
  __device__ float4 *coef(int b) const {
    return reinterpret_cast<float4 *>(base + C::kCoefOff) + b * C::kNCol;
  }
  __device__ float4 *cfp(int b) const {
    return reinterpret_cast<float4 *>(base + C::kCfpOff) + b * C::kNCol;
  }
  __device__ float4 *cfq(int b) const {
    return reinterpret_cast<float4 *>(base + C::kCfqOff) + b * C::kNCol;
  }
  __device__ TileInfo *info(int slot) const {
    return reinterpret_cast<TileInfo *>(base + C::kInfoOff) + slot;
  }
  __device__ int *flags() const { return reinterpret_cast<int *>(base + C::kFlagOff); }
  __device__ uint32_t bar(int i) const {
    return smem_u32(base + C::kItemBarOff) + 8u * uint32_t(i);
  }
  __device__ const uint8_t **ent_addr() const {
    return reinterpret_cast<const uint8_t **>(base + C::kPrePlanOff);
  }
  __device__ int *ent_blk() const {
    return reinterpret_cast<int *>(base + C::kPrePlanOff + uint32_t(kSelMax) * 8u);
  }
  // [0..2] the selection's count words, [3] the planned entry count, [4] 1 = the CTA's first
  // item is planned, [5] its tiles gathered ahead (during QKFIN), [6] the request's past
  // (item_preplan)
  __device__ int *prewords() const { return reinterpret_cast<int *>(base + C::kPreWordsOff); }
  // the plan's tile words and the entries' TMA rows (ItemCfg::kTileWordsOff, kTmaRowOff)
  __device__ int *tilewords() const { return reinterpret_cast<int *>(base + C::kTileWordsOff); }
  __device__ int *tmarow() const { return reinterpret_cast<int *>(base + C::kTmaRowOff); }
};
// Tile word bits (the plan): the entries gathered by TMA, generic writes (copies or injected
// rows), a step row.
constexpr uint32_t kTwTmaMask = 0xffu, kTwGeneric = 0x100u, kTwInject = 0x200u;

// Arrival count of item barrier i (0: a slot the configuration does not use). panel_full: two
// arrivals per producer thread, after its own copies landed (cp.async.wait_all; a pre-issued tile:
// cp.async.wait_group 0) and its proxy fence (a TMA-only tile: 2 x 32 per producer warp, by the
// warp's lane 0 in one counted arrive after the warp's __syncwarp), plus pt 0's arrive.expect_tx of
// the tile's TMA boxes when map 1 is valid. local_q: G = 1 and G = 2 (the item's main-head Q^T rows
// are the CTA's own consumer warps', QKFIN): q_full of buffer 0 takes the 8 consumer warps'
// arrivals besides the producer threads' (phase_item_qfull_arrive)
template <class C>
__device__ __forceinline__ uint32_t item_bar_count(int i, bool use_tma, bool local_q = false) {
  const auto in = [&](int base, int n) { return i >= base && i < base + n; };
  if (in(kBPanelFull, C::kPanelSlots))
    return use_tma ? uint32_t(2 * kProdThreads + 1) : uint32_t(2 * kProdThreads);
  if (in(kBQFull, 2))
    return uint32_t(kProdThreads) + (local_q && i == kBQFull ? uint32_t(kConsumerWarps) : 0u);
  if (in(kBPanelEmpty, C::kPanelSlots)) // the issuer's TileInfo release (issue_pv) and the commit
                                        // after the tile's PV, the slot's MMA release
    return 2u;
  if (in(kBQEmpty, 2) || in(kBSFull, C::kNB) || in(kBOFull, C::kNB))
    return 1u;
  if (in(kBSFree, C::kNB)) // s_free unused (issue_qk), not initialized
    return 0u;
  if (in(kBPFull, C::kNB) || in(kBOFree, C::kNB) || in(kBPReady, C::kNB))
    return 4u;
  return 0u;
}

// ---- the merge of one (column, record) into the state (shared by tiles and segment records) ----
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
  // a uses 2^(M - Mn) only if M < Mn = lse, b uses 2^(lse - Mn) only if lse < Mn = M: one
  // exponential 2^(min(M, lse) - Mn) serves both (the same argument and value: bitwise)
  const float e1 = tc_exp2(__fsub_rn(fminf(M, lse), Mn));
  const float a = M == Mn ? 1.f : e1;
  const float b = lse == Mn ? 1.f : e1;
  W = __fadd_rn(__fmul_rn(W, a), b);
  M = Mn;
  return MergeCoef{a, b};
}
__device__ __forceinline__ float merged_lse(float M, float W) {
  return W > 0.f ? __fadd_rn(M, log2f(W)) : -INFINITY;
}
// The item's value acc / W (the whole-range kernel's merged_value): the IEEE quotient div.rn per
// value, 0 for a dead column (W = 0). Used by merge_direct, seg_record_deferred and seg_merge_item.
__device__ __forceinline__ float merged_value(float acc, float W) {
  return W > 0.f ? __fdiv_rn(acc, W) : 0.f;
}

// Column = head; a column is valid for the token's heads.
template <class C> __device__ __forceinline__ bool col_valid(int col, int heads) {
  return col < heads;
}

// The kPvIn slot s of (token, column): pvin_off(tok, s, h) of the head's arena (main heads in the
// main arena, tail heads h - 16 in the tail arena); the G = 2 segment records lie in the slots g
// and g + 2 (seg_chunk_rec below).
constexpr int kLayerMainHeads = 16;
static_assert(
    kLayerHeadsMax == kLayerMainHeads + ::m3ia::kTailMaxHeads &&
        kLayerHeadsMax == ::m3ia::tp7m::region::kOImgHeads,
    "the layer item's heads: 16 main + the ABI's tail heads, every head slot of the O image");
static_assert(kLayerMainHeads == kMaxHeads,
              "the main heads are the main arena's kMaxHeads PV record sets of a token");
template <class C>
__device__ __forceinline__ uint8_t *seg_slot_at(const ItemArgs &a, int unit, int s, int col) {
  return col < kLayerMainHeads ? a.pv_main + arena::pvin_off(unit, s, col)
                               : a.pv_tail + arena::pvin_off(unit, s, col - kLayerMainHeads);
}
// Four tagged records per 16-dim chunk. The first eight payload words hold BF16 pairs.
// Payload words 8 and 9 are zero. The last record publishes the FP32 LSE and epoch check
// after a release fence; the reader acquires it before loading the first three records.
constexpr int kSegChunkRecs = 4;
constexpr int kSegChunkWords = 3 * kSegChunkRecs;
constexpr int kSegLseWord = 10, kSegCheckWord = 11;
constexpr int kSegPubRec = kSegChunkRecs - 1;
constexpr int kSegChunksPerSlot = 6;                // chunks of a column in one kPvIn slot
constexpr int kSegChunks = kVDim / 16;              // 12 chunks per column: 48 records, 768 B
static_assert(kSegChunkWords == 8 + 2 + 2 && kSegCheckWord + 1 == kSegChunkWords &&
                  kSegCheckWord / 3 == kSegPubRec && kSegLseWord / 3 == kSegPubRec &&
                  2 * kSegChunksPerSlot == kSegChunks &&
                  kSegChunkRecs * kSegChunksPerSlot <= arena::kAttnRecPerHead &&
                  kLayerSegMax <= 2 && kLayerSegMax + 2 <= arena::kSegSlots &&
                  arena::kPvIn % 32 == 0 && (size_t(arena::kAttnRecPerHead) * 16) % 32 == 0,
              "the tagged BF16 segment record: 12 chunks x 4 records in the segment slots g and "
              "g + 2 (G <= 2), each chunk two whole 32-B sectors");
template <class C>
__device__ __forceinline__ uint8_t *seg_chunk_rec(const ItemArgs &a, int unit, int g, int col,
                                                  int q, int k) {
  const int s = q >= kSegChunksPerSlot ? 1 : 0;
  return seg_slot_at<C>(a, unit, g + 2 * s, col) +
         size_t(16 * (kSegChunkRecs * (q - kSegChunksPerSlot * s) + k));
}
// The record words are not the plain slot epoch: the kPvIn slots are a shared slot region (the
// whole-range kernel and the other instances store their segment records there: O values, FP32
// lse and tagged records), and a plain epoch could equal a value of another format. Word 3 of
// every record is the tag nonfinite_tag(e) (ia_m3_sync.cuh): a NaN as an FP32 word and in the
// pair's high bf16 for every epoch, injective over any 2^23 consecutive epochs. The check word
// seg_check(e) = kSegCheckMagic | (e >> 23) is a signaling NaN for every epoch, also as the high
// bf16 of a pair, so no FP32 or bf16 arithmetic result of those writers (finite, +-Inf or the
// canonical NaN) and no nonfinite_tag (mantissa bit 22 set) equals it, and with record 3's tag it
// carries the whole 32-bit epoch: record 3 matches only when this call's writer stored it. The
// writer stores records 0..2 before its fence.release.gpu and record 3 after it; the reader's
// fence.acquire.gpu after it observed that record 3 orders its loads of records 0..2 after the
// writer's stores of them (the release / acquire pattern), so they return this call's words.
// Records 0..2 carry the tag of the record format; the reader does not test them. Writers
// (seg_chunk_store, the empty-segment records) and the reader (seg_chunk_load) take the words from
// here.
constexpr uint32_t kSegCheckMagic = 0x7FA5D200u;
static_assert((kSegCheckMagic & 0xFF800000u) == 0x7F800000u &&
                  (kSegCheckMagic & 0x00400000u) == 0u && (kSegCheckMagic & 0x003FFE00u) != 0u &&
                  (kSegCheckMagic & 0x000001FFu) == 0u,
              "the check word: an FP32 signaling NaN (also as the high bf16 of a pair) for every "
              "value of the epoch's bits 31..23 in its bits 8..0");
template <class C> __device__ __forceinline__ uint32_t seg_epoch(const ItemArgs &a, int col) {
  return col < kLayerMainHeads ? a.epoch : a.tail_epoch;
}
__device__ __forceinline__ uint32_t seg_check(uint32_t e) { return kSegCheckMagic | (e >> 23); }
// Word j of an empty segment's chunk (zero values, lse = -inf, the check word).
__device__ __forceinline__ uint32_t seg_empty_word(int j, uint32_t e) {
  return j == kSegLseWord ? __float_as_uint(-INFINITY) : j == kSegCheckWord ? seg_check(e) : 0u;
}
// Records k0 .. k1 - 1 of chunk q of segment g's record of column col, from the chunk words w.
template <class C>
__device__ __forceinline__ void seg_chunk_recs(const ItemArgs &a, int unit, int g, int col, int q,
                                               const uint32_t (&w)[kSegChunkWords], int k0,
                                               int k1) {
  const uint32_t tag = nonfinite_tag(seg_epoch<C>(a, col));
  uint8_t *rec = seg_chunk_rec<C>(a, unit, g, col, q, 0);
#pragma unroll
  for (int k = k0; k < k1; ++k)
    st_rec_gpu(rec + 16 * k, w[3 * k], w[3 * k + 1], w[3 * k + 2], tag);
}
// Chunk q of segment g's record of column col from its words w: records 0..2, fence.release.gpu,
// record 3 (seg_chunk_load's acquire pairs with it).
template <class C>
__device__ __forceinline__ void seg_chunk_store(const ItemArgs &a, int unit, int g, int col, int q,
                                                const uint32_t (&w)[kSegChunkWords]) {
  seg_chunk_recs<C>(a, unit, g, col, q, w, 0, kSegPubRec);
  asm volatile("fence.release.gpu;" ::: "memory");
  seg_chunk_recs<C>(a, unit, g, col, q, w, kSegPubRec, kSegChunkRecs);
}
// The first load of record 3 of chunk q of segment g's record of column col (single 16-B
// ld.relaxed.gpu), for seg_chunk_load.
template <class C>
__device__ __forceinline__ void seg_chunk_peek(const ItemArgs &a, int unit, int g, int col, int q,
                                               uint64_t &lo, uint64_t &hi) {
  ld_rec_gpu(seg_chunk_rec<C>(a, unit, g, col, q, kSegPubRec), lo, hi);
}
// Chunk q of segment g's record of column col into w: record 3 (lo, hi: seg_chunk_peek's load)
// polled until its tag and check word are the call's, then fence.acquire.gpu, then records 0..2.
template <class C>
__device__ __forceinline__ void seg_chunk_load(const ItemArgs &a, int unit, int g, int col, int q,
                                               uint64_t lo, uint64_t hi,
                                               uint32_t (&w)[kSegChunkWords]) {
  const uint32_t e = seg_epoch<C>(a, col);
  const uint64_t pub = uint64_t(seg_check(e)) | (uint64_t(nonfinite_tag(e)) << 32);
  const uint8_t *rec = seg_chunk_rec<C>(a, unit, g, col, q, 0);
  while (hi != pub)
    ld_rec_gpu(rec + 16 * kSegPubRec, lo, hi);
  fence_acquire_gpu();
  w[3 * kSegPubRec] = uint32_t(lo);
  w[3 * kSegPubRec + 1] = uint32_t(lo >> 32);
  w[3 * kSegPubRec + 2] = uint32_t(hi);
#pragma unroll
  for (int k = 0; k < kSegPubRec; ++k) {
    ld_rec_gpu(rec + 16 * k, lo, hi);
    w[3 * k] = uint32_t(lo);
    w[3 * k + 1] = uint32_t(lo >> 32);
    w[3 * k + 2] = uint32_t(hi);
  }
}
__device__ __forceinline__ uint32_t atom_add_relaxed_gpu(uint32_t *p, uint32_t v) {
  uint32_t old;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
// G = 2: the last arrival's merge of one (head slot, 16-dim chunk) work item of the token.
// own = this CTA's segment g_own: its packed BF16 pairs y and lse own_lse (an
// empty segment: zeros and -inf); the other segment's chunk is read once published
// (seg_chunk_load, from the first load of its record 3 in pub_lo, pub_hi). Segment order g = 0, 1,
// per value on the widened BF16 values (merge_step's coefficients, acc = fma(b, o, RN(acc a)) over
// the records whose b != 0, then merged_value, div.rn(acc, W)), then the one bf16 rounding; the O
// image codes and scale byte as merge_direct from the bf16 values (16-B chunk store, the group amax
// of lanes lane, lane ^ 1: every lane of the warp calls this, act = the lane holds an item, live =
// its head slot exists).
template <class C>
__device__ __forceinline__ void seg_merge_item(const ItemArgs &a, int unit, int g_own, int col,
                                               int q, bool act, bool live, const uint32_t (&y)[8],
                                               float own_lse, uint64_t pub_lo, uint64_t pub_hi) {
  const int g_oth = 1 - g_own;
  float lse_o = -INFINITY;
  uint32_t other[kSegChunkWords] = {};
  if (live) {
    seg_chunk_load<C>(a, unit, g_oth, col, q, pub_lo, pub_hi, other);
    lse_o = __uint_as_float(other[kSegLseWord]);
  }
  uint32_t m = 0u;
  uint32_t r[8]; // the merged values (word i = the bf16 values of dims 16 q + 2 i, + 1)
#pragma unroll
  for (int i = 0; i < 8; ++i)
    r[i] = 0u;
  if (live) {
    float M = -INFINITY, W = 0.f;
    // segment order: g = 0, then g = 1
    const MergeCoef mc0 = merge_step(M, W, g_own == 0 ? own_lse : lse_o);
    const MergeCoef mc1 = merge_step(M, W, g_own == 1 ? own_lse : lse_o);
    const bool use0 = mc0.b != 0.f, use1 = mc1.b != 0.f;
    // each pair of FP32 values (dims 16 q + 2 i, + 1) through packed FP32 operations (FMUL2 /
    // FFMA2: each half the scalar form's IEEE operation on the same operands: acc = fma(b, o,
    // RN(acc a)) per segment in segment order), then merged_value per value (div.rn when W > 0,
    // else +0) and one cvt.rn.bf16x2 (each half the RN bf16 of f32_to_bf16_bits); the words'
    // magnitude maximum as a tree (an unsigned maximum is order-free)
    const float2 a0 = make_float2(mc0.a, mc0.a), b0 = make_float2(mc0.b, mc0.b);
    const float2 a1 = make_float2(mc1.a, mc1.a), b1 = make_float2(mc1.b, mc1.b);
    uint32_t mw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 yo = make_float2(bf16_lo(y[i]), bf16_hi(y[i]));
      const float2 xo = make_float2(bf16_lo(other[i]), bf16_hi(other[i]));
      const float2 o0 = g_own == 0 ? yo : xo, o1 = g_own == 0 ? xo : yo;
      float2 acc = make_float2(0.f, 0.f);
      if (use0)
        acc = __ffma2_rn(b0, o0, __fmul2_rn(acc, a0));
      if (use1)
        acc = __ffma2_rn(b1, o1, __fmul2_rn(acc, a1));
      const uint32_t pb = pack_bf16x2(merged_value(acc.x, W), merged_value(acc.y, W));
      r[i] = pb;
      mw[i] = pb & 0x7fff7fffu;
    }
    // the halfwise maxima of the eight words by umax16x2, then the two halves': the same maximum
#pragma unroll
    for (int s = 4; s >= 1; s >>= 1)
#pragma unroll
      for (int i = 0; i < s; ++i)
        mw[i] = umax16x2(mw[i], mw[i + s]);
    m = (mw[0] & 0xffffu) > (mw[0] >> 16) ? (mw[0] & 0xffffu) : (mw[0] >> 16);
  }
  // the group amax: the maxima of the group's two chunks (every lane of the warp takes part; lanes
  // without a live item hold 0, below every magnitude, and their partner's item is not live either)
  const uint32_t mo = __shfl_xor_sync(0xffffffffu, m, 1);
  const uint32_t amax = m > mo ? m : mo;
  if (act) {
    if (!live) { // a head slot the rank does not have: zero codes, scale byte 127
      *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(
                                                 unit, col, 16 * q)) = make_uint4(0u, 0u, 0u, 0u);
      if ((q & 1) == 0)
        a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, col, 16 * q)] = uint8_t(mx_scale_byte(0));
    } else {
      const int tok = unit, h = col;
      const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
      const float mul = mx_scale_mul(e);
      const uint32_t pm = qmx_payload_mask(e);
      uint32_t cw[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // the scaling of each word's two values by one FMUL2 (each half the scalar RN product)
        const uint32_t v0 = r[2 * k], v1 = r[2 * k + 1];
        const float2 s0 = __fmul2_rn(make_float2(bf16_lo(v0), bf16_hi(v0)), make_float2(mul, mul));
        const float2 s1 = __fmul2_rn(make_float2(bf16_lo(v1), bf16_hi(v1)), make_float2(mul, mul));
        const uint32_t c0 = e4m3x2_from_f32(s0.x, s0.y) & pm & 0xffffu;
        const uint32_t c1 = e4m3x2_from_f32(s1.x, s1.y) & pm & 0xffffu;
        cw[k] = c0 | (c1 << 16);
      }
      *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(tok, h, 16 * q)) =
          make_uint4(cw[0], cw[1], cw[2], cw[3]);
      if ((q & 1) == 0)
        a.pv_main[::m3ia::tp7m::region::oimg_sf_off(tok, h, 16 * q)] = uint8_t(mx_scale_byte(e));
    }
  }
}
// One warp, 32 dims (dims 32 dd + lane) of (token, head): the O image codes of the group and
// its scale byte from the bf16 values v (the MX exponent of the group's bf16 amax; E4M3 of v 2^-e,
// satfinite; zero when e = -127).
__device__ __forceinline__ void oimg_store_group(uint8_t *arena, int tok, int h, int dd, uint16_t v,
                                                 int lane) {
  // the group's bf16 magnitude maximum (an unsigned maximum: one redux.sync instead of the
  // five-level butterfly)
  const uint32_t amax = __reduce_max_sync(0xffffffffu, uint32_t(v) & 0x7fffu);
  const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
  const uint32_t code =
      e4m3_from_f32(__fmul_rn(bf16_bits_to_f32(v), mx_scale_mul(e))) & qmx_payload_mask(e) & 0xffu;
  arena[::m3ia::tp7m::region::oimg_code_off(tok, h, 32 * dd + lane)] = uint8_t(code);
  if (lane == 0)
    arena[::m3ia::tp7m::region::oimg_sf_off(tok, h, 32 * dd)] = uint8_t(mx_scale_byte(e));
}
// The O image of an item without tiles (G = 1, producer_loop), by a group of nwarps warps (warp
// index gw, lane; named barrier bar of bar_threads threads), one column per warp at a time, lanes
// over the 192 dims: every value of a valid head is +0 (no valid key: W = 0, whose value is +0 as
// for merge_direct's dead column), coded by oimg_store_group (zero codes, scale byte of e = -127);
// the head slots past the rank's heads get zero codes with scale byte 127. Then the group's
// barrier and one release arrival on kCntOImage.
template <class C>
__device__ void empty_item_oimg(const ItemArgs &a, int unit, int gw, int nwarps, int lane, int bar,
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
#pragma unroll
    for (int dd = 0; dd < 6; ++dd)
      oimg_store_group(a.pv_main, unit, col, dd, uint16_t(0), lane);
  }
  // every thread of the group stored its part of the token's image; the image is read by the
  // OPROJ units' bulk copies: each writer fences its generic stores to the async proxy before the
  // barrier that precedes the release
  attn::fence_proxy_async_global();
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
// G = 1: the token's O image from the item's last-tile state staged in shared memory
// (stage_f [20][192] FP32 accumulator, stage_w [kNCol] the columns' W; stage_lse is not staged at G
// = 1 and not read here); no segment record is written (G = 1: no merger reads one) and none is
// read back from L2. Per value: the item's result rec = bf16(div.rn(acc, W)) (merged_value), then
// the one-record
// merge from the empty state in its closed form (below: value = rec except -0 -> +0; a dead
// column's W = 0 gives rec = +0). Then one kCntOImage arrival for the token's group and the token's
// one kCntPvIn arrival (the ABI's per-call count). Work items = (head slot, 16-dim chunk): 20 x 12
// = 240; item gw * 32 + lane on every lane of warps gw < nwarps (the eight consumer warps, one
// step: items 224..239 on lanes 0..15 of warp 7; the producer warps hold no item and only take part
// in the CTA barrier at the end). A lane codes its chunk's 16 values and writes them with one 16-B
// store (the 16 dims are one 16-B chunk of the image row: kpos 192 h + 16 q is a multiple of 16);
// the 32-dim group's amax is the maximum of the two lanes holding its chunks (q, q ^ 1 = lane, lane
// ^ 1: 32 items per warp and 12 per head are even), the scale byte is stored by the even chunk's
// lane.
template <class C>
__device__ void merge_direct(const ItemArgs &a, int unit, const float *stage_f,
                             const float *stage_w, const float *stage_lse, int gw, int nwarps,
                             int lane, int bar, int bar_threads, uint32_t *pvin_word) {
  constexpr int kChunks = kVDim / 16; // 12 chunks of 16 dims per head slot
  constexpr int kItems = ::m3ia::tp7m::region::kOImgHeads * kChunks; // 240
  constexpr int kPerWarp = 32; // items per warp and step (every lane)
  static_assert(kPerWarp % 2 == 0 && kChunks % 2 == 0 && kVDim % 32 == 0 && kPerWarp <= 32,
                "a 32-dim group's two chunks are on lanes lane, lane ^ 1 of one warp");
#pragma unroll 1
  for (int base = gw * kPerWarp; base < kItems; base += nwarps * kPerWarp) { // warp-uniform
    const int it = base + lane;
    const bool act = lane < kPerWarp && it < kItems;
    const int col = act ? it / kChunks : 0, q = act ? it - col * kChunks : 0;
    const bool live = act && col_valid<C>(col, a.heads);
    uint32_t v2[8]; // the chunk's 16 bf16 values, pairs (dims 16 q + 2 k, + 1) in word k
    uint32_t m = 0u;
    if (live) {
      // the item's result bf16(div.rn(acc, W)) (merged_value; G = 1: no merger reads a segment
      // record, none is written), then the one-record merge from the empty state in closed form: a
      // live record (W > 0, lse finite) gives M = lse, W' = 1, a = 0, b = 1, value = fma(1, rec,
      // RN(0 x 0)) = rec except -0 -> +0 (the quotient by W' = 1 is the value itself); a dead one
      // (lse = -inf, W = 0: rec = merged_value's +0) gives +0 = rec. So value = (rec == -0) ? +0
      // : rec, the bits of the merge_step / fma / quotient chain of that one-record merge
      // (stage_lse is not read here)
      const float4 *src = reinterpret_cast<const float4 *>(stage_f + col * kVDim + 16 * q);
      const float W = stage_w[col];
      const bool wpos = W > 0.f;
      uint32_t mw[8]; // the words' magnitudes, reduced as a tree below (an unsigned maximum is
                      // order-free; the -0 -> +0 select changes no magnitude)
      // slot i reads the chunk's 16-B quarter (i + rot) & 3, rot = (q >> 1) & 3: the chunk stride
      // is 64 B, so in one slot every lane of a q parity read the same four banks (10-way
      // conflicts); rotated, the lanes spread over four bank groups. v2 / mw hold the words in slot
      // order (the maximum is order-free); the code words are rotated back into dim order before
      // the store (the same values, codes and bytes)
      const int rot = (q >> 1) & 3;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 f = src[(i + rot) & 3];
        const float x[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          // the pair's merged_value (div.rn(x, W)) and one bf16x2 rounding (each half rounded as
          // f32_to_bf16_bits; +0 for a dead column, W = 0)
          uint32_t pb = 0u;
          if (wpos)
            pb = pack_bf16x2(merged_value(x[2 * k], W), merged_value(x[2 * k + 1], W));
          // both halves at once: t = the halves' magnitudes; t + 0x7fff per half sets the half's
          // bit 15 exactly when its magnitude is nonzero (at most 0xfffe: no carry into the other
          // half), so the AND below clears the sign of a zero half only (-0 -> +0); the magnitudes'
          // maximum by umax16x2
          const uint32_t t = pb & 0x7fff7fffu;
          v2[2 * i + k] = pb & (((t + 0x7fff7fffu) & 0x80008000u) | 0x7fff7fffu);
          mw[2 * i + k] = t;
        }
      }
#pragma unroll
      for (int s = 4; s >= 1; s >>= 1)
#pragma unroll
        for (int i = 0; i < s; ++i)
          mw[i] = umax16x2(mw[i], mw[i + s]);
      m = (mw[0] & 0xffffu) > (mw[0] >> 16) ? (mw[0] & 0xffffu) : (mw[0] >> 16);
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k)
        v2[k] = 0u;
    }
    // the group amax: the maxima of the group's two chunks (every lane of the warp takes part;
    // lanes without a live item hold 0, below every magnitude, and their partner's item is not live
    // either)
    const uint32_t mo = __shfl_xor_sync(0xffffffffu, m, 1);
    const uint32_t amax = m > mo ? m : mo;
    if (!act)
      continue;
    if (!live) { // a head slot the rank does not have: zero codes, scale byte 127
      *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(
                                                 unit, col, 16 * q)) = make_uint4(0u, 0u, 0u, 0u);
      if ((q & 1) == 0)
        a.pv_main[::m3ia::tp7m::region::oimg_sf_off(unit, col, 16 * q)] = uint8_t(mx_scale_byte(0));
      continue;
    }
    const int tok = unit, h = col;
    const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
    const float mul = mx_scale_mul(e);
    const uint32_t pm = qmx_payload_mask(e);
    uint32_t cs[4]; // code words in slot order (slot i = the chunk's quarter (i + rot) & 3)
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 s0 =
          __fmul2_rn(make_float2(bf16_lo(v2[2 * k]), bf16_hi(v2[2 * k])), make_float2(mul, mul));
      const float2 s1 = __fmul2_rn(make_float2(bf16_lo(v2[2 * k + 1]), bf16_hi(v2[2 * k + 1])),
                                   make_float2(mul, mul));
      const uint32_t c0 = e4m3x2_from_f32(s0.x, s0.y) & pm & 0xffffu;
      const uint32_t c1 = e4m3x2_from_f32(s1.x, s1.y) & pm & 0xffffu;
      cs[k] = c0 | (c1 << 16);
    }
    // dim order: cw[p] = cs[(p - rot) & 3] (a rotation by rot & 1, then by rot & 2)
    const int rot = (q >> 1) & 3;
    uint32_t t[4], cw[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
      t[p] = (rot & 1) ? cs[(p + 3) & 3] : cs[p];
#pragma unroll
    for (int p = 0; p < 4; ++p)
      cw[p] = (rot & 2) ? t[(p + 2) & 3] : t[p];
    *reinterpret_cast<uint4 *>(a.pv_main + ::m3ia::tp7m::region::oimg_code_off(tok, h, 16 * q)) =
        make_uint4(cw[0], cw[1], cw[2], cw[3]);
    if ((q & 1) == 0)
      a.pv_main[::m3ia::tp7m::region::oimg_sf_off(tok, h, 16 * q)] = uint8_t(mx_scale_byte(e));
  }
  // every thread of the group stored its part of the token's image; each writer fences its generic
  // stores to the async proxy (the OPROJ units' bulk copies read the image) before the barrier
  attn::fence_proxy_async_global();
  named_sync(bar, bar_threads);
  if (gw == 0 && lane == 0) {
    red_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
    // the token's kPvIn arrival (G = 1: its only segment), after the image's: relaxed, since no
    // thread of any call waits on it at G = 1 (no merger; G is a function of the call's N, the same
    // for every call of this counter set B): only its count matters (the line ends at the per-call
    // arrivals x use count), so it needs no second release fence
    red_relaxed_gpu_add(pvin_word, 1u);
  }
}

// =====================================================================================================================
// Producer group (warps 8..10, pt = 0..95): claims items, plans their tiles, loads Q^T, gathers the
// panels.
// =====================================================================================================================
struct PendingGroup { // one committed cp.async group not yet signaled: a Q^T buffer or a tile
  int kind;           // 1 Q^T, 2 tile
  uint32_t idx;       // Q^T buffer / tile index
  int slot, inject, req, past;
  int tile; // the tile's index in the item's plan (its block ids at ent_blk()[8 tile ..])
};
// The wait of a producer thread for slot j % S before tile j (j >= S) rewrites it: panel_empty of
// the slot, the phase of tile j - S (S = 5 slots over kNB = 4 buffers): two arrivals per phase,
// the tcgen05.commit issued right after the PV's o_full commit (it tracks every earlier MMA of the
// issuing lane, the tile's QK included: the release of the slot's async-proxy readers) and the
// issuer's arrival after its own TileInfo reads and its p_ready wait (issue_pv: the release of the
// generic readers, the issuer; WG0 reads no TileInfo).
template <class C> __device__ __forceinline__ void wait_slot_free(const Smem<C> &sm, uint32_t j) {
  const int slot = int(j % uint32_t(C::kPanelSlots));
  const uint32_t ph = ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u;
  // five panel slots over four S / P / O buffers: panel_empty of the slot is the slot's
  // whole release, two arrivals per use: the tcgen05.commit after the tile's PV (it tracks every
  // MMA of the tile, QK included: the async-proxy readers) and the issuer's TileInfo release
  // (issue_pv). Per-slot phases: the slot's next phase needs tile j's MMAs, hence tile j's
  // panel_full, hence this thread's own arrival for tile j after this wait, so a waiter is never
  // two phases behind (a dependency, not timing)
  mbar_wait(sm.bar(kBPanelEmpty + slot), ph);
}
template <class C> struct ProducerState {
  uint32_t tile;  // tiles issued by this CTA
  uint32_t qitem; // Q^T loads issued
};

// A committed group g is complete (every producer thread waited for it, push_group): inject the K8
// rows of a tile, fence the generic writes to the async proxy, arrive.
template <class C>
__device__ __forceinline__ void signal_group(const ItemArgs &a, const Smem<C> &sm,
                                             const PendingGroup g, int pt) {
  if (g.kind == 2 && g.inject) {
    named_sync(
        kBarProd,
        kProdThreads); // every thread's copies of the tile completed (zero fill of the step's rows)
    const uint32_t panel = sm.panel_s(g.slot);
    // the block ids from the plan (the producer threads never read a TileInfo: warp 8 writes only
    // its flags word, at G != 2)
    const int *blk8 = sm.ent_blk() + g.tile * kTileBlocks;
    for (int idx = pt; idx < kTokPerReq * 16; idx += kProdThreads) {
      const int r8 = idx >> 4, c16 = idx & 15, pos = g.past + r8, blk = pos >> 4;
      int e = -1;
#pragma unroll
      for (int q = 0; q < kTileBlocks; ++q)
        if (blk8[q] == blk)
          e = q;
      if (e >= 0) { // the two K8 records of the chunk (dims 16 c16 .. + 15), tag = the slot epoch
        const int tok = g.req * kTokPerReq + r8;
        uint64_t klo[2], khi[2];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
          ld_rec_gpu(a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh), klo[hh], khi[hh]);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const uint8_t *rec = a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh);
          uint64_t lo = klo[hh], hi = khi[hh];
          while (uint32_t(hi >> 32) != a.epoch)
            ld_rec_gpu(rec, lo, hi);
          sts_64(panel + panel_off128(e * kBlockRows + (pos & 15), c16) + 8u * uint32_t(hh),
                 make_uint2(uint32_t(lo), uint32_t(lo >> 32)));
        }
      }
    }
  }
  fence_proxy_async_smem();
  if (g.kind == 2) // a tile completed through its group (gathered during QKFIN): two arrivals per
                   // producer thread (with map 1, pt 0's arrive.expect_tx came at its issue)
    mbar_arrive_count(sm.bar(kBPanelFull + g.slot), 2u);
  else
    mbar_arrive(sm.bar(g.kind == 1 ? kBQFull + int(g.idx) : kBPanelFull + g.slot));
}
// One TMA box of the K pool (map 1: 128 B x 16 rows, 128-B swizzle) into shared memory, completing
// on mbar.
__device__ __forceinline__ void tma_box_2d(uint32_t dst, const void *tmap, int x, int y,
                                           uint32_t mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
               "l"(tmap), "r"(x), "r"(y), "r"(mbar)
               : "memory");
}
// The step's K rows (positions past .. past + 7) of the tile's blocks (blk8: the tile's 8 block ids
// from the plan) from the K8 records (tag = the slot epoch), into the panel rows the gather left
// unwritten for them (block e = the last entry of the tile holding the row's block). Every producer
// thread its share; no wait on the tile's copies.
template <class C>
__device__ __forceinline__ void inject_k8(const ItemArgs &a, const int *blk8, uint32_t panel,
                                          int req, int past, int pt) {
  for (int idx = pt; idx < kTokPerReq * 16; idx += kProdThreads) {
    const int r8 = idx >> 4, c16 = idx & 15, pos = past + r8, blk = pos >> 4;
    int e = -1;
#pragma unroll
    for (int q = 0; q < kTileBlocks; ++q)
      if (blk8[q] == blk)
        e = q;
    if (e >= 0) { // the two K8 records of the chunk (dims 16 c16 .. + 15)
      const int tok = req * kTokPerReq + r8;
      uint64_t klo[2], khi[2];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ld_rec_gpu(a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh), klo[hh], khi[hh]);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const uint8_t *rec = a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh);
        uint64_t lo = klo[hh], hi = khi[hh];
        while (uint32_t(hi >> 32) != a.epoch)
          ld_rec_gpu(rec, lo, hi);
        sts_64(panel + panel_off128(e * kBlockRows + (pos & 15), c16) + 8u * uint32_t(hh),
               make_uint2(uint32_t(lo), uint32_t(lo >> 32)));
      }
    }
  }
}
// A group was just committed: wait for it (cp.async.wait_group 0) and signal it at once, from the
// caller's registers (no group is pending across a push).
template <class C>
__device__ __forceinline__ void push_group(const ItemArgs &a, const Smem<C> &sm,
                                           const PendingGroup &g, int pt) {
  cp_async_wait_0();
  signal_group<C>(a, sm, g, pt);
}

// The selection of token tok (request req) into the plan (block ids and block row addresses
// of the token's tiles, padded to whole tiles with -1 / zero16; the entries in record order);
// returns the entry count. Every producer thread; ends with a producer barrier.
template <class C>
__device__ int plan_selection(const ItemArgs &a, const Smem<C> &sm, int tok, int req, int pt) {
  static_assert(
      arena::kSelRecPerTok <= kProdThreads && 6 * (arena::kSelRecPerTok - 1) >= kSelMax &&
          arena::kSelRecSlots == 6,
      "one selection record per producer thread; the entry records cover the 128 entries");
  int *fl = sm.prewords() - 12, *eb = sm.ent_blk(); // fl[12..14]: the selection's count words
  const uint8_t **ea = sm.ent_addr();
  const int btrow =
      a.req_id != nullptr ? a.req_id[req] : req; // the request's block-table row, early
  const int past = a.past[req];
  if (pt < arena::kSelRecPerTok) {
    const uint8_t *p = a.arena_main + arena::selrec_off(tok, pt);
    uint64_t lo, hi;
    ld_rec(p, lo, hi);
    while (uint32_t(hi >> 32) != a.epoch)
      ld_rec(p, lo, hi);
    const uint32_t w[3] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi)};
    if (pt == 0) {
      fl[12] = int(w[0]);
      fl[13] = int(w[1]);
      fl[14] = int(w[2]);
    } else {
#pragma unroll
      for (int q = 0; q < arena::kSelRecSlots; ++q) {
        const int e = arena::kSelRecSlots * (pt - 1) + q;
        if (e < kSelMax)
          eb[e] = int((w[q >> 1] >> (16 * (q & 1))) &
                      0xffffu); // the entry's slot (logical block id / 8)
      }
    }
  }
  named_sync(kBarProd, kProdThreads);
  const uint32_t w0 = uint32_t(fl[12]), w1 = uint32_t(fl[13]);
  const int count = min(arena::sel_count(uint32_t(fl[14])), kSelMax);
  const int padded = (count + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
  // the thread's entries (at most two): their block ids first, then their block-table loads
  // together, then the block row address arithmetic
  constexpr int kPer = (kSelMax + kProdThreads - 1) / kProdThreads;
  int blks[kPer], pages[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int e = pt + kProdThreads * k;
    int blk = -1;
    if (e < count) { // the owner of entry e: the run of the owner counts that holds it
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
    blks[k] = blk;
  }
#pragma unroll
  for (int k = 0; k < kPer; ++k)
    pages[k] = blks[k] >= 0 ? a.btab[size_t(btrow) * a.bt_pitch + (blks[k] >> 5)] : 0;
  // the thread's entries in place (entry e at position e; each thread writes only its own
  // entries, so no barrier precedes these writes; the barrier below orders them before the tile
  // words)
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    const int e = pt + kProdThreads * k;
    if (e < padded) {
      const int blk = blks[k];
      eb[e] = blk;
      ea[e] = blk >= 0 ? a.kpool + (size_t(pages[k]) * 32 + size_t(blk & 31)) * kBlockRows * kKDim
                       : a.zero16;
      // the entry's TMA row of map 1: the block's first pool row (padding: rows past the pool,
      // which load zeros)
      sm.tmarow()[e] =
          blk >= 0 ? int((int64_t(pages[k]) * 32 + int64_t(blk & 31)) * kBlockRows) : a.k_pool_rows;
    }
  }
  named_sync(kBarProd, kProdThreads);
  // the tile words (one thread per tile): the entries gathered by TMA (every entry whose rows are
  // all history rows, or padding, when map 1 is valid), generic writes (an entry by block-wise
  // copies, or a step row to inject), a step row
  for (int t = pt; t < padded / kTileBlocks; t += kProdThreads) {
    uint32_t cpmask = 0u;
    bool inject = false;
#pragma unroll
    for (int q = 0; q < kTileBlocks; ++q) {
      const int blk = eb[t * kTileBlocks + q];
      inject |= blk >= 0 && blk * kBlockRows + kBlockRows > past &&
                blk * kBlockRows <= past + kTokPerReq - 1;
      if (a.use_tma == 0 || (blk >= 0 && blk * kBlockRows + kBlockRows > past))
        cpmask |= 1u << q;
    }
    sm.tilewords()[t] = int((~cpmask & kTwTmaMask) | (cpmask != 0u || inject ? kTwGeneric : 0u) |
                            (inject ? kTwInject : 0u));
  }
  named_sync(kBarProd, kProdThreads);
  return count;
}

// Tile ti (< t1) of the item (unit, g) into panel slot `slot` ahead of ITEM (during QKFIN), from
// the plan's tile word: warp 8 lane 0 writes its TileInfo flags word at G != 2 (the issuer forms
// the same flags from the plan and does not read it) (pad = 0: the tile's group is signaled through
// push_group -> signal_group, whose producer threads fence their generic writes before panel_full)
// and makes pt 0's arrive.expect_tx of its TMA bytes; every producer thread issues its share of the
// TMA boxes (map 1, as producer_loop) and copies its share of the other entries (block-wise
// cp.async, entry e by warp e % 3, rows at or past the history zero-filled: the step's rows are
// injected at the signal, after a producer barrier that orders every thread's zero fill before
// them). The caller commits one cp.async group per tile; panel_full then completes once the boxes
// landed and every producer thread made its two arrivals in signal_group. Every producer thread.
template <class C>
__device__ __forceinline__ void preissue_tile(const ItemArgs &a, const Smem<C> &sm, int slot,
                                              int ti, int t0, int t1, int past, int pt) {
  const uint32_t tw = uint32_t(sm.tilewords()[ti]);
  const uint32_t tmamask = tw & kTwTmaMask, cpmask = ~tw & kTwTmaMask;
  const int *blk8 = sm.ent_blk() + ti * kTileBlocks;
  const uint32_t panel = sm.panel_s(slot);
  const int pw = pt >> 5, lane = pt & 31;
  // only the flags word (pad bit 0: a pre-issued tile's generic writes are fenced in signal_group);
  // none at G = 2; the issuer forms the same flags from the plan
  if (pw == 0 && lane == 0) {
    if (a.G != 2)
      sm.info(slot)->flags = (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0);
    if (a.use_tma)
      mbar_arrive_expect_tx(sm.bar(kBPanelFull + slot),
                            uint32_t(__popc(tmamask)) * (uint32_t(kBlockRows) * 256u));
  }
  {
    const int e = pw + 3 * (lane >> 1), c2 = lane & 1;
    if (lane < 6 && e < kTileBlocks && ((tmamask >> e) & 1u))
      tma_box_2d(panel + uint32_t(c2) * kRegion128Bytes +
                     uint32_t(e) * (uint32_t(kBlockRows) * 128u),
                 a.ktmap, 128 * c2, sm.tmarow()[ti * kTileBlocks + e], sm.bar(kBPanelFull + slot));
  }
  if (cpmask == 0u)
    return;
  const int lrow = lane >> 4, lc16 = pt & 15;
#pragma unroll 1
  for (int e = pw; e < kTileBlocks; e += kProdThreads / 32) {
    if (((cpmask >> e) & 1u) == 0u)
      continue;
    const int blk = blk8[e];
    const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
    const uint8_t *rows =
        sm.ent_addr()[ti * kTileBlocks + e] + size_t(lrow) * kKDim + size_t(lc16) * 16u;
#pragma unroll
    for (int s2 = 0; s2 < kBlockRows / 2; ++s2) {
      const bool live = 2 * s2 + lrow < hist;
      const uint32_t dst = panel + panel_off128(e * kBlockRows + 2 * s2 + lrow, lc16);
      cp_async_16_zfill(dst, live ? rows + size_t(2 * s2) * kKDim : a.zero16, live ? 16u : 0u);
    }
  }
}
// The tiles of the CTA's first item gathered during QKFIN (item_preissue); 2 with the TMA pre-issue
// (the boxes of more pre-issued tiles compete with QKFIN's partial loads)
constexpr int kPreTiles = 2;
// The CTA's first item (k = cta, placed statically): its tile range from the plan.
template <class C>
__device__ __forceinline__ void first_item_range(const ItemArgs &a, int cta, int nsel, int &t0,
                                                 int &t1) {
  const int g = cta % a.G;
  const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
  const int tps = kTokTilesMax / a.G;
  t0 = min(g * tps, ntile_all);
  t1 = min((g + 1) * tps, ntile_all);
}
// Producer group (pt < 96), during PROJ (after the CTA's last PROJ page was issued): the plan of
// the CTA's first item (selection records polled for the slot epoch, block ids and row addresses)
// into the plan area above the unit engine's op scratch. Only rank0's selection publication is
// waited for.
template <class C>
__device__ void item_preplan(const ItemArgs &a, const Smem<C> &sm, int cta, int pt) {
  const int n_items = a.n_tokens * a.G;
  int *pw = sm.prewords();
  if (cta >= n_items) {
    if (pt == 0)
      pw[4] = 0;
    return;
  }
  const int unit = cta / a.G, req = unit / kTokPerReq;
  const int nsel = plan_selection<C>(a, sm, unit, req, pt);
  if (pt == 0) {
    pw[3] = nsel;
    pw[4] = 1;
    // the tiles item_preissue gathers ahead (its first min(kPreTiles, tiles) tiles), written here:
    // named barrier 6 (every thread of the CTA, attention_body) orders it before item_preissue and
    // producer_loop read it
    int t0, t1;
    first_item_range<C>(a, cta, nsel, t0, t1);
    pw[5] = min(kPreTiles, max(t1 - t0, 0));
    pw[6] = a.past[req]; // the request's history, for item_preissue and the first item (no global
                         // load at QKFIN start)
  }
}
// Producer group, at the start of QKFIN (the ring and the item's op scratch are free; the item
// barriers initialized and fenced before named barrier 6 (attention_body), so the boxes may
// complete on them): the first kPreTiles tiles of the planned first item (pw[5], item_preplan) into
// panel slots 0 .. kPreTiles - 1 (preissue_tile: TileInfo, TMA boxes and copies; one cp.async group
// per tile, committed). They are signaled in ITEM (producer_loop) after the K8 injection, which
// needs QKFIN's records.
template <class C>
__device__ void item_preissue(const ItemArgs &a, const Smem<C> &sm, int cta, int pt) {
  static_assert(C::kPanelSlots >= kPreTiles, "panel slots for the pre-issued tiles");
  int *pw = sm.prewords();
  // no producer barrier here: the plan's words, written by pt 0 after the plan's last barrier, are
  // ordered before these reads by named barrier 6 (every thread of the CTA, attention_body) between
  // item_preplan and this call
  if (pw[4] == 0)
    return;
  const int past = pw[6]; // a.past[req], read during PROJ by item_preplan (ordered by named barrier
                          // 6, as the words above; no producer barrier)
  int t0, t1;
  first_item_range<C>(a, cta, pw[3], t0, t1);
  const int npre = pw[5]; // min(kPreTiles, tiles), item_preplan
  for (int i = 0; i < npre; ++i) {
    preissue_tile<C>(a, sm, i, t0 + i, t0, t1, past, pt);
    cp_async_commit();
  }
  // no producer barrier after the pre-issue: pw[5] is item_preplan's (ordered by named barrier 6),
  // and no producer thread reads another's pre-issue writes (warp 8's TileInfo flags word, written
  // at G != 2 only, is not read; each thread's copies are its own cp.async groups, the boxes
  // complete on panel_full)
}

template <class C>
__device__ void producer_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int pt) {
  ProducerState<C> ps{};
  int *fl = sm.flags();
  // The groups (Q^T, tiles gathered during QKFIN) are complete when pushed and signaled at once
  // (push_group); the tiles gathered here are signaled without a group: a generic tile by each
  // producer thread itself (cp.async.wait_all, proxy fence, two arrivals), a TMA-only tile by each
  // producer warp's lane 0 after the warp's __syncwarp (one counted arrive of 2 x 32 per warp)
  const int units = a.n_tokens;
  const int n_items = units * a.G;
  int k = cta < n_items ? cta : -1;
  int xq_tok = -1;
  int el_unit = -1; // G = 2: the CTA's non-empty segment item, whose arrival pt 32 makes below
  for (;;) {
    // N G <= kGrid (ia_tp7m_item_phase.cuh: at most one item per CTA), so a claim would fail; the
    // CTA's failed claim and its selection ACK are made at the start of OPROJ (item_claim_ack), off
    // the issuer's path (its lookahead QK of the end marker precedes the last tile's PV) and off
    // the item's end
    if (k < 0)
      break;
    const int unit = k / a.G, g = k - unit * a.G;
    const int req = unit / kTokPerReq;
    xq_tok = unit; // the token whose xq image lines are discarded at the loop's end
    // The CTA's only item (N G <= kGrid) is its first, k == cta: planned during PROJ by
    // item_preplan (prewords()[4] = 1) and its first tiles gathered during QKFIN (their cp.async
    // groups committed by item_preissue; no CTA barrier follows QKFIN: they are complete once
    // push_group's cp.async.wait_group 0, below, returned, before their signal). The request's
    // history from the plan words (item_preplan; ordered before this read by named barrier 6 of
    // attention_body, every thread of the CTA, which the producer group passes after writing them;
    // item_preissue has no producer barrier)
    const int past = sm.prewords()[6];
    const int npre = sm.prewords()[5];
    // the thread's Q8 records of the item's token are loaded now, ahead of the plan (validated and
    // stored below)
    constexpr int kQRecs = (kLayerHeadsMax * 32 + kProdThreads - 1) / kProdThreads;
    uint64_t qlo[kQRecs], qhi[kQRecs];
    // G = 1: the main heads' Q^T rows of the CTA's (only, pre-planned) item come from its own
    // consumer warps (their own q_full arrivals); only the tail heads' Q8 records are polled. G = 2
    // likewise: each segment CTA's consumer warps compute its token's main-head rows
    // (ia_tp7m_qkfin.cuh phase_qkfin)
    const int hq0 = a.G <= 2 ? kLayerMainHeads : 0;
#pragma unroll
    for (int q = 0; q < kQRecs; ++q) {
      const int idx = pt + kProdThreads * q, h = idx >> 5, l = idx & 31;
      qlo[q] = 0u;
      qhi[q] = 0u;
      if (idx < kLayerHeadsMax * 32 && h < a.heads && h >= hq0) {
        const bool tl = h >= kLayerMainHeads;
        ld_rec_gpu((tl ? a.arena_tail : a.arena_main) +
                       arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l),
                   qlo[q], qhi[q]);
      }
    }
    // ---- plan: the segment's tile range ----
    int t0, t1;
    {
      const int nsel = sm.prewords()[3];
      const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
      const int tps = kTokTilesMax / a.G;
      t0 = min(g * tps, ntile_all);
      t1 = min((g + 1) * tps, ntile_all);
    }
    if (t0 >= t1) {
      if (a.G == 2) {
        // G = 2, an empty segment (the token's selection has at most kTokTilesMax / 2 tiles:
        // segment 1; no tile at all: both): the token's segment arrival (relaxed, issued first:
        // each chunk carries its own release) and the segment's tagged empty record
        // (seg_empty_word: zero values, lse = -inf, the check word; each thread's records 0..2,
        // one fence.release.gpu, then its records 3, as seg_chunk_store); the last arrival's merge
        // runs after the roles on all 12 warps (item_merge_deferred kind 4: seg_record_deferred
        // with an empty own segment), signaled through the flags (pt 0's stores, read after
        // item_cta's end and a CTA barrier; the CTA's WG1 sets no kind for an item without tiles)
        uint32_t old = 0u;
        if (pt == 0)
          old = atom_add_relaxed_gpu(a.seg_cnt + unit, 1u);
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
          if (pass == 1)
            asm volatile("fence.release.gpu;" ::: "memory");
          for (int i = pt; i < C::kNCol * kSegChunks; i += kProdThreads) {
            const int col = i / kSegChunks, q = i - col * kSegChunks;
            if (col_valid<C>(col, a.heads)) {
              const uint32_t e = seg_epoch<C>(a, col);
              uint32_t w[kSegChunkWords];
#pragma unroll
              for (int j = 0; j < kSegChunkWords; ++j)
                w[j] = seg_empty_word(j, e);
              if (pass == 0)
                seg_chunk_recs<C>(a, unit, g, col, q, w, 0, kSegPubRec);
              else
                seg_chunk_recs<C>(a, unit, g, col, q, w, kSegPubRec, kSegChunkRecs);
            }
          }
        }
        if (pt == 0 && old == uint32_t(a.G) * a.use - 1u) {
          fl[3] = 4;
          fl[4] = unit;
          fl[5] = g;
        }
        k = -1;
        continue;
      }
      // an item without tiles (G = 1): the arrival and, when last, the empty O image
      // (empty_item_oimg; no segment record is written: nothing reads one at G = 1). Its consumer
      // warps' q_full arrivals complete no phase that anyone waits, no QK; the producer group does
      // not sync with them. The first barrier orders every producer thread's read of fl[1] for
      // the CTA's preceding tile-less item before pt 0 rewrites it
      named_sync(kBarProd, kProdThreads);
      if (pt == 0) {
        __threadfence();
        const uint32_t old = atom_add_acq_rel_gpu(a.seg_cnt + unit, 1u);
        fl[1] = old == uint32_t(a.G) * a.use - 1u;
      }
      named_sync(kBarProd, kProdThreads);
      if (fl[1])
        empty_item_oimg<C>(a, unit, pt >> 5, kProdThreads / 32, pt & 31, kBarProd, kProdThreads);
      k = -1;
      continue;
    }
    if (a.G == 2)
      el_unit = unit;
    // ---- Q^T of the item ----
    const int qb = int(ps.qitem % uint32_t(C::kNQ));
    if (ps.qitem >= uint32_t(C::kNQ))
      mbar_wait(sm.bar(kBQEmpty + qb), ((ps.qitem / uint32_t(C::kNQ)) - 1u) & 1u);
    {
      const uint32_t qt = sm.qt_s(qb);
      // the thread's records were loaded together before the plan (one round trip when they are
      // published); each is validated by its tag and stored; the ones not yet valid are re-polled
      // together (every pending record's load issued in one sweep, so a poll round costs one L2
      // round trip however many records are still pending)
      uint32_t pending = 0u;
#pragma unroll
      for (int k = 0; k < kQRecs; ++k) {
        const int idx = pt + kProdThreads * k, h = idx >> 5;
        if (idx < kLayerHeadsMax * 32 && h < a.heads && h >= hq0)
          pending |= 1u << k;
      }
#pragma unroll 1
      for (;;) {
#pragma unroll
        for (int k = 0; k < kQRecs; ++k) {
          if ((pending >> k) & 1u) {
            const int idx = pt + kProdThreads * k, h = idx >> 5, l = idx & 31;
            const bool tl = h >= kLayerMainHeads;
            const uint32_t tag = tl ? a.tail_epoch : a.epoch;
            if (uint32_t(qhi[k] >> 32) == tag) {
              sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
                     make_uint2(uint32_t(qlo[k]), uint32_t(qlo[k] >> 32)));
              pending &= ~(1u << k);
            }
          }
        }
        if (pending == 0u)
          break;
#pragma unroll
        for (int k = 0; k < kQRecs; ++k) {
          if ((pending >> k) & 1u) {
            const int idx = pt + kProdThreads * k, h = idx >> 5, l = idx & 31;
            const bool tl = h >= kLayerMainHeads;
            ld_rec_gpu((tl ? a.arena_tail : a.arena_main) +
                           arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l),
                       qlo[k], qhi[k]);
          }
        }
      }
      // G <= 2: the consumer warps' main-head rows reach the issuer through their own q_full
      // arrivals (phase_item_qfull_arrive: each writer fenced its generic stores to the async
      // proxy, then __syncwarp and lane 0's arrival); the producer threads' q_full arrivals below
      // cover the tail rows they stored, without a sync with them
      cp_async_commit(); // (an empty group)
      push_group(a, sm, PendingGroup{1, uint32_t(qb), 0, 0, 0, 0}, pt);
      ++ps.qitem;
    }
    // ---- tiles ----
    // The item's tiles in three code regions, so that the per-tile loop of the TMA-only
    // tiles (every tile but the pre-issued ones and the step's generic tile) holds no code of the
    // other kinds (never-executed code inside an ITEM tile loop costs issue time per instruction
    // and tile): (1) the pre-issued tiles (the item's first npre tiles), (2) the inner loop of
    // the gathered tiles, which a generic tile leaves after its slot wait, its TileInfo word, the
    // expect_tx and its boxes, (3) that tile's copies, injection, proxy fence and arrivals.
    int ti = t0;
#pragma unroll 1
    for (; ti < t1 && ti - t0 < npre; ++ti) {
      const uint32_t j = ps.tile;
      const int slot = int(j % uint32_t(C::kPanelSlots));
      // gathered during QKFIN into slot j (= ti - t0 < kPreTiles, the CTA's first tiles), its
      // TileInfo written then: the group is complete, it is pushed for its signal (K8 injection,
      // proxy fence, panel_full) in commit order
      const bool inject = (uint32_t(sm.tilewords()[ti]) & kTwInject) != 0u;
      push_group(a, sm, PendingGroup{2, j, slot, int(inject), req, past, ti}, pt);
      ++ps.tile;
    }
    const int pw = pt >> 5, lane = pt & 31;
    // the op scratch's and the ring's shared bases, formed once and pinned in registers (identity
    // shuffles, opaque to ptxas): the gathered tiles' loop below addresses the slot barriers, the
    // panels, the TileInfo flags word and the plan's tile words / TMA rows from them instead of
    // re-deriving the base (S2R of the CTA's shared window, then the adds) at every tile; the
    // same addresses (Smem::bar / panel_s / info / tilewords / tmarow).
    static_assert(C::kPanelSlots == 5 && C::kRingPanels == 4 && sizeof(TileInfo) == 128u,
                  "the five panel slots: ring slots 0..3 and the op scratch panel");
    const uint32_t pbase = __shfl_sync(0xffffffffu, smem_u32(sm.base), lane);
    const uint32_t pring = __shfl_sync(0xffffffffu, smem_u32(sm.ring), lane);
    const uint32_t pbar = pbase + C::kItemBarOff;
#pragma unroll 1
    while (ti < t1) {
      uint32_t j, tw, tmamask, cpmask, panel;
      int slot;
      bool inject;
#pragma unroll 1
      for (;;) {
        j = ps.tile;
        slot = int(j % uint32_t(C::kPanelSlots));
        tw = lds_u32(pbase + C::kTileWordsOff + 4u * uint32_t(ti)); // sm.tilewords()[ti]
        tmamask = tw & kTwTmaMask;
        cpmask = ~tw & kTwTmaMask;
        const bool generic = (tw & kTwGeneric) != 0u;
        inject = (tw & kTwInject) != 0u;
        if (j >= uint32_t(C::kPanelSlots)) // wait_slot_free<C>(sm, j)
          mbar_wait(pbar + 8u * uint32_t(kBPanelEmpty + slot),
                    ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
        panel = slot < C::kRingPanels ? pring + uint32_t(slot) * kRingSlotBytes
                                      : pbase + C::kExtraPanelOff; // panel_s
        const uint32_t fbar = pbar + 8u * uint32_t(kBPanelFull + slot);
        // only the flags word, at G != 2 (at G = 2 none). The issuer forms the same flags
        // from the plan at every G (issue_qk) and does not read this word; the store stays for
        // the instruction layout this loop gets from CUDA 13.4 with it (a code-layout choice, no
        // value depends on it; re-check after a change of this loop or a compiler upgrade)
        if (pw == 0 && lane == 0) {
          if (a.G != 2) // sm.info(slot)->flags (TileInfo word 2)
            sts_u32(pbase + C::kInfoOff + 128u * uint32_t(slot) + 8u,
                    uint32_t((ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0) |
                             (generic ? kPadFlag : 0)));
          if (a.use_tma)
            mbar_arrive_expect_tx(fbar, uint32_t(__popc(tmamask)) * (uint32_t(kBlockRows) * 256u));
        }
        {
          const int e = pw + 3 * (lane >> 1), c2 = lane & 1;
          if (lane < 6 && e < kTileBlocks && ((tmamask >> e) & 1u))
            tma_box_2d(panel + uint32_t(c2) * kRegion128Bytes +
                           uint32_t(e) * (uint32_t(kBlockRows) * 128u),
                       a.ktmap, 128 * c2,
                       int(lds_u32(pbase + C::kTmaRowOff + 4u * uint32_t(ti * kTileBlocks + e))),
                       fbar); // sm.tmarow()
        }
        if (generic)
          break; // (3) below
        __syncwarp();
        if (lane == 0)
          mbar_arrive_count(fbar, 2u * 32u);
        ++ps.tile;
        if (++ti >= t1)
          break;
      }
      if (ti >= t1)
        break;
      // (3) the generic tile ti (its slot wait, TileInfo word, expect_tx and boxes made in the
      //   loop above)
      const int *blk8 = sm.ent_blk() + ti * kTileBlocks;
      if (cpmask) {
        const int lrow = lane >> 4, lc16 = pt & 15;
#pragma unroll 1
        for (int e = pw; e < kTileBlocks; e += kProdThreads / 32) {
          if (((cpmask >> e) & 1u) == 0u)
            continue;
          const int blk = blk8[e];
          const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
          int skip_lo = kBlockRows, skip_hi = kBlockRows;
          {
            const int lo = past - blk * kBlockRows; // row of position past in the block
            if (blk >= 0 && lo < kBlockRows && lo + kTokPerReq > 0) {
              int last = -1;
#pragma unroll
              for (int q = 0; q < kTileBlocks; ++q)
                if (blk8[q] == blk)
                  last = q;
              if (last == e) {
                skip_lo = max(lo, 0);
                skip_hi = min(lo + kTokPerReq, kBlockRows);
              }
            }
          }
          const uint8_t *rows =
              sm.ent_addr()[ti * kTileBlocks + e] + size_t(lrow) * kKDim + size_t(lc16) * 16u;
#pragma unroll
          for (int s2 = 0; s2 < kBlockRows / 2; ++s2) {
            const int r = 2 * s2 + lrow;
            const bool live = r < hist;
            const uint32_t dst = panel + panel_off128(e * kBlockRows + r, lc16);
            if (live || r < skip_lo || r >= skip_hi)
              cp_async_16_zfill(dst, live ? rows + size_t(2 * s2) * kKDim : a.zero16,
                                live ? 16u : 0u);
          }
        }
      }
      if (inject)
        inject_k8<C>(a, blk8, panel, req, past, pt);
      // every producer thread fences its own generic writes into the panel to the async proxy
      // before its arrivals: it waits for its own cp.async copies of the tile (cp.async.wait_all;
      // the thread's earlier copies completed long before), so they and its injected step rows
      // (inject_k8's shared stores, above) precede its fence.proxy.async.shared::cta, then makes
      // its two arrivals on panel_full at once. The issuer fences again after its panel_full wait
      // (issue_qk, TileInfo pad = 1).
      asm volatile("cp.async.wait_all;" ::: "memory");
      fence_proxy_async_smem();
      mbar_arrive_count(sm.bar(kBPanelFull + slot), 2u);
      ++ps.tile;
      ++ti;
    }
    k = -1;
  }
  // end marker: one more slot, no gather
  {
    const uint32_t j = ps.tile;
    const int slot = int(j % uint32_t(C::kPanelSlots));
    if (j >= uint32_t(C::kPanelSlots))
      wait_slot_free<C>(sm, j);
    if (a.G != 2 && pt == 0) // (at G = 2 the issuer derives the end from the plan)
      sm.info(slot)->flags = kEnd;
    mbar_arrive_count(sm.bar(kBPanelFull + slot), (a.use_tma && pt == 0) ? 3u : 2u);
  }

  // (the CTA's failed claim and its selection ACK are made at the start of OPROJ, item_claim_ack)
  // The token's xq image (NORM's MXFP8 rows, read only by this call's PROJ units through their
  // B-stage bulk copies; the next call's NORM rewrites it before its X-ready release, after which
  // alone PROJ reads it) is dead once every PROJ unit of the call has completed: threads pt < 17
  // + ta acquire the PROJ words of pass 0 (main heads 0..16, tail heads; each released after its
  // units' epilogues, i.e. after their copies landed; complete long before the item's last tile),
  // a producer barrier orders those acquires before every thread's discard, then threads pt < 56
  // discard the token's 128-B line of K block pt (codes [K block][kNCap][128 B]: one line per
  // (block, token); the scale bytes share lines with other tokens and stay). The dead lines are
  // then not written back to HBM.
  if (xq_tok >= 0) {
    if (pt <= kLayerMainHeads)
      while (!counter_reached(ld_acquire_gpu(a.proj_main_words + pt), a.proj_main_target)) {
      }
    else if (pt <= kLayerMainHeads + a.tail_heads)
      while (!counter_reached(ld_acquire_gpu(a.proj_tail_words + (pt - kLayerMainHeads - 1)),
                              a.proj_tail_target)) {
      }
    named_sync(kBarProd, kProdThreads);
    static_assert(arena::kXqTc % 128 == 0 && kProdThreads >= int(arena::kXqTcKBlocks),
                  "one line per K block and token");
    if (pt < int(arena::kXqTcKBlocks))
      asm volatile(
          "discard.global.L2 [%0], 128;" ::"l"(a.arena_main + arena::xq_tc_code_off(pt, xq_tok))
          : "memory");
  }
  // G = 2: the non-empty segment's arrival on the token's kCntPvIn word (the election's relaxed
  // atomic), made here, after the item's last gather and its end marker, a few tiles before the
  // item's end, so that its L2 round trip is off the item's epilogue; by producer thread 32 (warp
  // 9 lane 0), whose wait for the old value (its store to fl[11]) holds neither thread 0's OPROJ
  // prefetch nor any producer barrier (none follows in this phase before producer_sync).
  // seg_record_deferred reads fl[11] after item_cta and a CTA barrier and makes no arrival of its
  // own. The election stays the arrival order (exactly one of the token's G arrivals sees G x use
  // - 1); the merger polls the other segment's tagged records, which their writer stores
  // unconditionally after its roles (no wait of the writer depends on the merger).
  if (el_unit >= 0 && pt == 32)
    fl[11] = int(atom_add_relaxed_gpu(a.seg_cnt + el_unit, 1u));
}

// =====================================================================================================================
// MMA issuer (warp 11: the whole converged warp, one elect.sync lane issues).
// =====================================================================================================================
// The issuer's trailing commits. The end marker (tile nt) waits the slot of tile nt - kPanelSlots
// only and a Q^T buffer's q_empty is waited only by that buffer's next load, so the last tiles'
// slot releases and q_empty of the last kNQ items have no waiter. The phase end invalidates these
// barriers and the next phase reuses their bytes (OPROJ B stages / ring slots), so the issuer waits
// first: o_full of the last tile nt - 1, whose commit tracks every MMA of the item, and phase t /
// kPanelSlots of panel_empty slot t % kPanelSlots of the last kPanelSlots - 1 tiles (each takes a
// commit and the issuer's own arrival); then phase q / kNQ of buffer q % kNQ once item q's last QK
// completed (one outstanding phase per barrier: every earlier one was waited by the producer's
// reuse).
template <class C>
__device__ __forceinline__ void issuer_drain(const Smem<C> &sm, uint32_t nt, uint32_t nq) {
  constexpr uint32_t kS = uint32_t(C::kPanelSlots), kQ = uint32_t(C::kNQ);
  // the last PV's commit (o_full of tile nt - 1) tracks every MMA of the item
  if (nt > 0u)
    mbar_wait(sm.bar(kBOFull + int((nt - 1u) % uint32_t(C::kNB))),
              ((nt - 1u) / uint32_t(C::kNB)) & 1u);
  // the panel_empty commits of the last kS - 1 tiles (no producer wait follows them: the end
  // marker's slot waited tile nt - kS's phase): each phase waited, so no commit arrival is
  // pending at the barriers' invalidation
#pragma unroll 1
  for (uint32_t t = nt > kS - 1u ? nt - (kS - 1u) : 0u; t < nt; ++t)
    mbar_wait(sm.bar(kBPanelEmpty + int(t % kS)), (t / kS) & 1u);
#pragma unroll 1
  for (uint32_t q = nq > kQ ? nq - kQ : 0u; q < nq; ++q)
    mbar_wait(sm.bar(kBQEmpty + int(q % kQ)), (q / kQ) & 1u);
}
// Returns the number of tiles whose PV it issued.
template <class C>
__device__ uint32_t issuer_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem_in, int cta) {
  // the issuer warp runs converged (one elect.sync lane issues), so the TMEM base passes through a
  // full-warp redux (the same value on every lane: tmem_in is the CTA's one allocation)
  // and each tile's flags are formed from warp-uniform plan values (issue_qk): ptxas then holds
  // them, and the slot / parity / buffer counters of the warp-uniform loop, in uniform registers,
  // so the MMA operands are formed on the uniform datapath instead of one R2UR.BROADCAST per
  // operand and MMA.
  const uint32_t tmem = __reduce_max_sync(0xffffffffu, tmem_in);
  // each tile's flags from the item plan (the producer's TileInfo values: kFirst / kLast by
  // index, kEnd after the last tile, kPadFlag for a generic tile not pre-issued) as a warp-uniform
  // tile count and pad mask, no TileInfo read; the plan words precede named barrier 6
  // (attention_body), which this warp took part in.
  int lnt_u = 0;
  uint32_t padm_u = 0u;
  // plan flags at every G: at G = 1 the TileInfo word holds the same flags (the producer's kFirst /
  // kLast by index, kPadFlag for a generic tile past the pre-issued ones, kEnd after the last
  // tile), so the issuer does not load and reduce it after each panel_full wait
  int lnt = 0, npre = 0, lt0 = 0;
  if (cta < a.n_tokens * a.G) {
    int t0, t1;
    first_item_range<C>(a, cta, sm.prewords()[3], t0, t1);
    lt0 = t0;
    lnt = t1 > t0 ? t1 - t0 : 0;
    npre = sm.prewords()[5]; // min(kPreTiles, tiles): the pre-issued tiles, fenced by their
                             // producer threads
  }
  static_assert(kTokTilesMax <= 32, "one pad bit per tile of the item");
  const int ln = int(threadIdx.x & 31u);
  const bool pad =
      ln < lnt && ln >= npre && (uint32_t(sm.tilewords()[lt0 + ln]) & kTwGeneric) != 0u;
  padm_u = __reduce_or_sync(0xffffffffu, __ballot_sync(0xffffffffu, pad));
  lnt_u = int(__reduce_max_sync(0xffffffffu, uint32_t(lnt)));
  // QK at N = 24, the 20 live columns (heads < 16 + 4) rounded up to the M128 shape's N step of 8,
  // instead of 32 (a quarter less Q^T operand read per MMA); WG0 reads only S^T columns 0..19,
  // whose MMAs and values are bitwise the same (columns 24..31 are not written)
  constexpr uint32_t kIdQk = idesc_f8(128, 24, false, false);
  constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
  constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
  // lookahead: QK(j + 1) into the next S^T buffer while the softmax of tile j runs (four buffers,
  // S^T apart from O^T)
  uint32_t qi = 0;
  // qk_slot / qk_par = j % 5 and (j / 5) & 1 of issue_qk's j, pv_slot = j % 5 of issue_pv's
  // j, stepped per call instead of divided (the issuer runs only the lookahead loop below:
  // issue_qk once per j = 0, 1, .. up to the end marker, issue_pv once per j = 0, 1, .., nt - 1,
  // each in tile order)
  uint32_t qk_slot = 0u, qk_par = 0u, pv_slot = 0u;
  // Waits for tile j's panel and issues its QK; returns false at the end marker.
  const auto issue_qk = [&](uint32_t j) -> bool {
    const int slot = int(qk_slot);
    const uint32_t par = qk_par;
    const bool wrap = qk_slot == uint32_t(C::kPanelSlots) - 1u;
    qk_slot = wrap ? 0u : qk_slot + 1u;
    qk_par ^= wrap ? 1u : 0u;
    const int b = int(j % uint32_t(C::kNB));
    // the eight QK descriptors (panel slot `slot`, the one Q^T buffer 0) formed before this
    // tile's waits (register arithmetic only), so that after the last wait (o_full of tile j - 2,
    // below) only the MMAs issue
    uint64_t qka[8], qkb[8];
    uint32_t qkd = 0u, qkbar = 0u;
    const uint32_t alo = sdesc_lo(sm.panel_s(slot), 16u), blo = sdesc_lo(sm.qt_s(0), 16u);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      qka[k] =
          (uint64_t(kDescHi128) << 32) | uint64_t(alo + uint32_t((k >> 2) * 1024 + (k & 3) * 2));
      // (the same every tile: ptxas keeps them out of the loop)
      qkb[k] =
          (uint64_t(kDescHi128) << 32) | uint64_t(blo + uint32_t((k >> 2) * 256 + (k & 3) * 2));
      asm volatile(""
                   : "+l"(qka[k])); // formed here, ahead of the waits (ptxas would sink it
                                    // past them)
    }
    // the S^T buffer's TMEM address and its S-full barrier (the commit below), likewise
    qkd = tmem + C::tm_s(b);
    qkbar = sm.bar(kBSFull + b);
    asm volatile("" : "+r"(qkd), "+r"(qkbar));
    mbar_wait(sm.bar(kBPanelFull + slot), par);
    int flags, qb;
    // the one Q^T buffer 0 and, at every G, the flags from the plan
    static_assert(C::kNQ == 1, "the item's one Q^T buffer");
    flags = int(j) >= lnt_u ? kEnd
                            : ((j == 0u ? kFirst : 0) | (int(j) == lnt_u - 1 ? kLast : 0) |
                               (((padm_u >> j) & 1u) != 0u ? kPadFlag : 0));
    // the flags formed directly from the warp-uniform plan values (j, lnt_u, padm_u: the uniform
    // datapath needs no redux)
    qb = 0;
    if (IA_COLD(flags & kEnd))
      return false;
    if (IA_COLD(flags & kFirst)) {
      mbar_wait(sm.bar(kBQFull + qb), (qi / uint32_t(C::kNQ)) & 1u);
      ++qi;
    }
    // S^T buffer b read out (tile j - kNB's): no wait here - this warp waited p_ready(j - kNB) in
    // issue_pv(j - kNB), an earlier loop iteration (QK(j) issues in iteration j - 1, PV(j -
    // kNB) in iteration j - kNB), and each WG0 warp arrives on p_ready after its S^T loads of that
    // tile, their tcgen05.wait::ld and tcgen05.fence::before_thread_sync (softmax_loop) and a
    // __syncwarp; this warp's tcgen05.fence::after_thread_sync follows that wait (issue_pv) and
    // precedes these MMAs (below): the edge an s_free wait would give
    // the panel's cp.async copies / injected rows (generic proxy), observed through panel_full
    // (each writing producer thread also fenced its own generic writes before its arrivals:
    // producer_loop)
    if (flags & kPadFlag)
      fence_proxy_async_smem();
    // QK(j) issues once PV(j - 2), the latest PV issued before it, completed (its o_full commit):
    // the tensor pipe runs WG1's PV before the next QK instead of both at once
    if (j >= 2u)
      mbar_wait(sm.bar(kBOFull + int((j - 2u) % uint32_t(C::kNB))),
                ((j - 2u) / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    static_assert(kRegion128Bytes / 16u == 1024u && C::kNCol * 8 == 256,
                  "qk8_elect_d's step offsets");
    // (descriptors and addresses formed above; the S-full commit inside, after the MMAs)
    qk8_elect_d(qkd, qka, qkb, kIdQk, qkbar);
    if (IA_COLD(flags & kLast))
      tc_commit_elect(sm.bar(kBQEmpty + qb));
    return true;
  };
  const auto issue_pv = [&](uint32_t j) {
    const int slot = int(pv_slot);
    pv_slot = pv_slot == uint32_t(C::kPanelSlots) - 1u ? 0u : pv_slot + 1u;
    const int b = int(j % uint32_t(C::kNB));
    const uint32_t panel = sm.panel_s(slot), pt = sm.pt_s(b);
    // the MMA descriptors' low words formed ahead of the P-ready wait (register arithmetic only)
    const uint32_t v1lo = sdesc_lo(panel + kRegion128Bytes, kRegion128Bytes),
                   v3lo = sdesc_lo(panel + 64u, kRegion128Bytes), plo = sdesc_lo(pt, 4096u);
    // the twelve PV descriptors (V^T dims 64..191 and 0..63 of the slot's panel, P^T buffer b)
    // formed before the P-ready wait as well (register arithmetic only): after it only the MMAs
    // issue
    uint32_t pva[4], pvc[4], pvb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      pva[k] = v1lo + uint32_t(256 * k);
      pvc[k] = v3lo + uint32_t(256 * k);
      pvb[k] = plo + uint32_t(64 * k);
      asm volatile(""
                   : "+r"(pva[k]), "+r"(pvc[k]), "+r"(pvb[k])); // ahead of the wait, as
                                                                // issue_qk's
    }
    // P^T written (S^T read; the previous O^T of buffer b read: WG0 waited its o_free before
    // writing P^T)
    mbar_wait(sm.bar(kBPReady + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    // (128-B panel: the M128 MMA forms dims 64..191, the M64 MMA dims 0..63)
    pv8_elect_lo(tmem + C::tm_o128(b), tmem + C::tm_o64(b), pva, pvc, pvb, kIdPv128, kIdPv64);
    // o_full of buffer b (WG1's wait)
    tc_commit_elect(sm.bar(kBOFull + b));
    // the slot's MMA release: a second commit, on the slot's panel_empty (five slots: the
    // producer's wait_slot_free waits only that per-slot barrier)
    tc_commit_elect(sm.bar(kBPanelEmpty + slot));
    // the slot's TileInfo release (panel_empty: this arrival and the commit above), after the
    // p_ready(j) wait. No issuer lane reads the TileInfo word (plan flags at every G, issue_qk;
    // WG0 none); the producer writes the flags word at G = 1, unread, and rewrites it only after
    // its panel_empty wait; panel_empty takes two arrivals per phase, this one and the commit
    // above
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
      mbar_arrive(sm.bar(kBPanelEmpty + slot));
  };
  uint32_t nt = 0u; // tiles issued; the end marker is tile nt
  if (!issue_qk(0u))
    return 0u;
  for (uint32_t j = 0;; ++j) {
    const bool more = issue_qk(j + 1u); // S^T buffer of tile j + 1 - kNB
    issue_pv(j);
    if (!more) {
      nt = j + 1u;
      break;
    }
  }
  issuer_drain(sm, nt, qi);
  return nt;
}

// The warp's sums over its 32 lanes (keys) of the 20 live columns' p, in the whole-range kernel's
// tree (its xreduce32: each column's 32 values added pairwise over the lane bits 16, 8, 4, 2, 1 in
// that order, one RN add per pair of partial sums). The columns form two transposed groups so that
// no lane adds a padding column: columns 0..15 (on return s16 = column lane >> 1, on lanes 2 c and
// 2 c + 1) and columns 16..19 (s4 = column 16 + (lane >> 3), on lanes 8 k .. 8 k + 7). Every add
// takes the same two partial sums (of the same lane sets) as the 32-column tree, and RN addition
// is commutative, so each sum is that tree's bit for bit; a level's adds go in pairs through FADD2
// (each half the scalar RN add). Level 16 (xsum_l16) runs per column pair in the exponent loop
// (softmax_loop): a lane with bit 4 clear keeps columns 0..7, 16, 17 and sends 8..15, 18, 19, a
// lane with bit 4 set the reverse; its results a[0..7] are columns 8 b4 + 0..7, a[8], a[9]
// columns 16 + 2 b4 + 0, 1. xsum20_rest runs levels 8 .. 1.
// Level 16 of one pair of column pairs: lo the pair a lane with bit 4 clear keeps, hi the pair a
// lane with bit 4 set keeps.
__device__ __forceinline__ float2 xsum_l16(float2 lo, float2 hi, bool h16) {
  const float2 keep = h16 ? hi : lo, send = h16 ? lo : hi;
  const float r0 = __shfl_xor_sync(0xffffffffu, send.x, 16);
  const float r1 = __shfl_xor_sync(0xffffffffu, send.y, 16);
  return __fadd2_rn(keep, make_float2(r0, r1));
}
__device__ __forceinline__ void xsum20_rest(float (&a)[10], int lane, float &s16, float &s4) {
  // level 8: the 16-column group's a[0..3] (bit 3 clear) or a[4..7] (set), the four-column
  // group's a[8] or a[9]
  const bool h8 = (lane & 8) != 0;
  float g[5]; // g[0..3]: columns 8 b4 + 4 b3 + 0..3; g[4]: column 16 + 2 b4 + b3
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int il = i < 4 ? i : 8, ih = i < 4 ? i + 4 : 9;
    const float keep = h8 ? a[ih] : a[il];
    const float send = h8 ? a[il] : a[ih];
    a[il] = keep;
    a[ih] = __shfl_xor_sync(0xffffffffu, send, 8);
  }
#pragma unroll
  for (int i = 0; i < 4; i += 2) {
    const float2 t = __fadd2_rn(make_float2(a[i], a[i + 1]), make_float2(a[i + 4], a[i + 5]));
    g[i] = t.x;
    g[i + 1] = t.y;
  }
  g[4] = __fadd_rn(a[8], a[9]);
  // level 4: the 16-column group's g[0..1] (bit 2 clear) or g[2..3] (set); the four-column
  // group's one column with its partner's
  const bool h4 = (lane & 4) != 0;
  float r4[3];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float keep = h4 ? g[i + 2] : g[i];
    const float send = h4 ? g[i] : g[i + 2];
    g[i] = keep;
    r4[i] = __shfl_xor_sync(0xffffffffu, send, 4);
  }
  r4[2] = __shfl_xor_sync(0xffffffffu, g[4], 4);
  const float2 t4 = __fadd2_rn(make_float2(g[0], g[1]), make_float2(r4[0], r4[1]));
  const float u4 = __fadd_rn(g[4], r4[2]);
  // level 2: the 16-column group's t4.x (bit 1 clear) or t4.y (set); the four-column group's u4
  const bool h2 = (lane & 2) != 0;
  const float k2 = h2 ? t4.y : t4.x;
  const float r2a = __shfl_xor_sync(0xffffffffu, h2 ? t4.x : t4.y, 2);
  const float r2b = __shfl_xor_sync(0xffffffffu, u4, 2);
  const float2 t2 = __fadd2_rn(make_float2(k2, u4), make_float2(r2a, r2b));
  // level 1: each group's one column with its partner's
  const float r1a = __shfl_xor_sync(0xffffffffu, t2.x, 1);
  const float r1b = __shfl_xor_sync(0xffffffffu, t2.y, 1);
  const float2 t1 = __fadd2_rn(make_float2(t2.x, t2.y), make_float2(r1a, r1b));
  s16 = t1.x;
  s4 = t1.y;
}

// =====================================================================================================================
// WG0: softmax (warps 0..3; lane = key 32 w + lane).
// =====================================================================================================================
// (the tile's coefficients and the merge state are formed by WG1 warp 4 + kCoefQ, merge_loop)
template <class C>
__device__ void softmax_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                             int lane, int cta) {
  // the item barriers' shared base, formed once and pinned in a register (an identity shuffle,
  // opaque to ptxas): the per-tile waits and arrivals below address bar0 + 8 i instead of
  // re-deriving the base (S2R of the CTA's shared window, then the adds) at every tile; the same
  // addresses.
  const uint32_t bar0 = __shfl_sync(0xffffffffu, sm.bar(0), int(threadIdx.x & 31u));
  const auto sbar = [&](int i) -> uint32_t { return bar0 + 8u * uint32_t(i); };
  // the op scratch's shared base, pinned likewise; the per-tile maxima rows, the mc row, the
  // columns' mc and sums in the coefficient area and the P^T buffer are addressed from it, so no
  // tile re-derives the base (st.shared / ld.shared at the offsets of Smem's red(), coef(), pt_s())
  const uint32_t sb0 = __shfl_sync(0xffffffffu, smem_u32(sm.base), int(threadIdx.x & 31u));
  // the tail columns' head predicate (column 16 + t live iff 16 + t < heads, a call
  // constant) as an additive bias per column (0 or -inf), formed once instead of a compare and a
  // select per column and tile (below)
  float tbias[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
    tbias[t] = kLayerMainHeads + t < a.heads ? 0.f : -INFINITY;
  const int key = warp * 32 + lane, e = key >> 4, r = key & 15;
  // the maxima line of this warp: columns 20..31 are never live, -inf once here instead of every
  // tile (the line is written only by this lane: the columns 0..19 per tile below) (both maxima
  // rows: they are double-buffered by tile parity, red(0, 0) / red(1, 0))
  if (lane == 0) {
    float4 *dst = reinterpret_cast<float4 *>(sm.red(0, 0) + warp * 32);
    float4 *dst1 = reinterpret_cast<float4 *>(sm.red(1, 0) + warp * 32);
#pragma unroll
    for (int q = 5; q < 8; ++q) {
      dst[q] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      dst1[q] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }
  }
  // the CTA's one item (pre-planned, ia_tp7m_item_phase.cuh: item k on CTA k, N G <= kGrid)
  // and its tiles' parameters from the item's plan (item_preplan: prewords, ent_blk), which the
  // producer group wrote before its bar.arrive 7 and this warp's bar.sync 7 (attention_body, before
  // ITEM) published; the plan is not written again in the phase. These are exactly the values the
  // producer copies into a tile's TileInfo (preissue_tile / producer_loop: the entries ent_blk()[8
  // ti ..], past, tok = unit % 8, kFirst / kLast by ti = t0 / t1 - 1, the end marker after tile
  // t1 - 1), so WG0 neither waits panel_full(j) nor reads TileInfo: QK(j), which its S-full(j)
  // wait follows, is issued only after the issuer's panel_full(j) wait.
  int lt0 = 0, lnt = 0, lunit = 0, ltok = 0, lpast = 0;
  if (cta < a.n_tokens * a.G) { // (an item-less CTA: lnt = 0, the end marker first)
    lunit = cta / a.G;
    ltok = lunit % kTokPerReq;
    lpast = sm.prewords()[6];
    int t0, t1;
    first_item_range<C>(a, cta, sm.prewords()[3], t0, t1);
    lt0 = t0;
    lnt = t1 > t0 ? t1 - t0 : 0;
  }
  for (uint32_t j = 0;; ++j) {
    const int b = int(j % uint32_t(C::kNB));
    const bool end = int(j) >= lnt;
    const int flags = end ? kEnd : ((j == 0u ? kFirst : 0) | (int(j) == lnt - 1 ? kLast : 0));
    const int ti_tok = ltok, past = lpast;
    const int blk = end ? -1 : sm.ent_blk()[(lt0 + int(j)) * kTileBlocks + e];
    if (j >= uint32_t(C::kNB))
      mbar_wait(sbar(kBOFree + b), ((j / uint32_t(C::kNB)) - 1u) & 1u); // buffer b of tile j - kNB
                                                                        // merged
    if (IA_COLD(flags & kEnd)) { // (WG1 derives the end from the plan)
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sbar(kBPFull + b));
      break;
    }
    const int pos = blk * kBlockRows + r;
    const bool key_ok = blk >= 0 && pos <= past + kTokPerReq - 1;
    // the key's head mask (chunk-independent) and the key bias formed ahead of the S-full wait
    // instead of after the S^T loads
    uint32_t vbits_t = 0u;
    if (key_ok && pos <= past + ti_tok)
      vbits_t = a.heads >= 32 ? 0xffffffffu : ((1u << a.heads) - 1u);
    const float kb_t = vbits_t != 0u ? 0.f : -INFINITY;
    mbar_wait(sbar(kBSFull + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    const uint32_t s_t = tmem_at(tmem + C::tm_s(b), warp, 0u);
    const uint32_t pt = sb0 + C::kPtOff + uint32_t(b) * C::kPtBytes; // pt_s(b)
    for (int ch = 0; ch < C::kChunks; ++ch) {
      float s[32];
      // only the 20 live columns (0..19: heads < 16 + 4) of S^T; the others are -inf below
      float s16[16], s4[4];
      tmem_ld_w<16>(s_t, s16);
      tmem_ld_w<4>(s_t + 16u, s4);
#pragma unroll
      for (int i = 0; i < 32; ++i)
        s[i] = i < 16 ? s16[i] : i < 20 ? s4[i - 16] : -INFINITY;
      tc_ld_wait();
      // (the S^T buffer's release follows the column maxima, off the S -> max path; its waiter is
      // the QK of tile j + kNB)
      // columns >= kLiveCols are never valid (the key's head mask holds the heads < 16 + 4); their
      // -inf / p = 0 is produced without their reductions and exponentials
      constexpr int kLiveCols = 20;
      static_assert(kLiveCols >= kLayerHeadsMax, "every head column below kLiveCols");
      // column i of a valid key is valid iff i < heads; the columns < 16 are always heads, so one
      // key predicate decides them: the key predicate of the main columns 0..15 as one additive
      // bias per key (0 or -inf) on packed FADD2 pairs instead of a select per column (s + 0 = s
      // for every finite s, -0 aside, whose sign reaches no value: d = RN(RN(s c) - mc) of the
      // FMUL2 / FADD2 below and ex2 give the same results; s + -inf = -inf); the tail columns
      // 16..19 take the heads per call (tbias, below)
      const float kb = kb_t; // (= vbits_t != 0 ? 0 : -inf, formed ahead of the S-full wait)
#pragma unroll
      for (int i = 0; i < kLayerMainHeads; i += 2) {
        const float2 v = __fadd2_rn(make_float2(s[i], s[i + 1]), make_float2(kb, kb));
        s[i] = v.x;
        s[i + 1] = v.y;
      }
      // the tail columns 16..19: the key bias plus the column's head bias (tbias, above) by two
      // packed FADD2 per pair instead of a compare and two selects per column: a valid key and
      // head gives s + 0 + 0 = s (-0 aside, whose sign reaches no value, as the main columns'
      // bias above), any invalid one -inf (s + -inf = -inf, -inf + 0 = -inf); the columns >= 20
      // are never live: -inf
      static_assert(kLiveCols == kLayerMainHeads + 4, "four tail columns");
#pragma unroll
      for (int i = kLayerMainHeads; i < kLiveCols; i += 2) {
        const float2 v =
            __fadd2_rn(__fadd2_rn(make_float2(s[i], s[i + 1]), make_float2(kb, kb)),
                       make_float2(tbias[i - kLayerMainHeads], tbias[i + 1 - kLayerMainHeads]));
        s[i] = v.x;
        s[i + 1] = v.y;
      }
#pragma unroll
      for (int i = kLiveCols; i < 32; ++i)
        s[i] = -INFINITY;
      // the warp's column maxima: redux.sync.max over the 32 keys (every lane gets column i's in
      // mw; a max is exact: the S values are finite or -inf); the maxima rows double-buffered by
      // tile parity (red(0, 0) / red(1, 0)): the WG0 barrier after the maxima is the only one per
      // tile, so a warp may write tile j + 1's maxima while another still reads tile j's (a warp
      // cannot reach tile j + 2's maxima before every warp passed the barrier of tile j + 1, which
      // follows its reads of tile j's); the column sums go to buffer b's coefficient area. The 20
      // warp-uniform maxima are stored by lane 0 (five 16-B stores; the columns >= 20 hold -inf
      // from the loop's start) instead of a lane select per column
      float mw[kLiveCols];
#pragma unroll
      for (int i = 0; i < kLiveCols; ++i)
        mw[i] = warp_max(s[i]);
      if (lane == 0) {
        // columns 20..31 hold -inf from the loop's start
        constexpr int kQ = kLiveCols / 4;
        // red(j & 1, 0) + warp * 32 floats
        const uint32_t dsts = sb0 + C::kRedOff + (j & 1u) * 1024u + uint32_t(warp) * 128u;
#pragma unroll
        for (int q = 0; q < kQ; ++q)
          sts_128(dsts + 16u * uint32_t(q),
                  make_uint4(__float_as_uint(mw[4 * q]), __float_as_uint(mw[4 * q + 1]),
                             __float_as_uint(mw[4 * q + 2]), __float_as_uint(mw[4 * q + 3])));
      }
      // the S^T buffer read out (its loads waited above): the fence orders this thread's S^T loads
      // before its later thread syncs (the __syncwarp before its warp's p_ready arrival below): the
      // issuer's wait for p_ready(j) is the release of S^T buffer b for QK(j + kNB) (issue_qk), so
      // no s_free arrival is made here
      tc_fence_before();
      // no item header: WG1 derives each tile's flags, unit and segment from the item's plan as
      // this loop does (merge_loop)
      named_sync(kBarWg0, 128);
      const uint32_t srcs = sb0 + C::kRedOff + (j & 1u) * 1024u + uint32_t(lane) * 4u;
      const float m = fmaxf(fmaxf(lds_f32(srcs), lds_f32(srcs + 128u)),
                            fmaxf(lds_f32(srcs + 256u), lds_f32(srcs + 384u)));
      // mc = RN(m c) without a -inf select: c = RN(scale log2 e) is finite and > 0 (the FMUL2 /
      // FADD2 below relies on the same), so a column without a valid key (m = -inf) gives -inf, and
      // a finite m a finite product (|m| <= 256 x 448^2 for E4M3 Q8 / K8 codes: no overflow)
      const float mc = __fmul_rn(m, a.c);
      // the columns' mc into buffer b's coefficient area at once (warp 0; the area of tile j is
      // rewritten for tile j + kNB only after that tile's o_free wait)
      if (warp == 0 && lane < kLiveCols) // coef(b) float [80 + lane]
        sts_u32(sb0 + C::kCoefOff + uint32_t(b) * uint32_t(C::kNCol * 16) +
                    (80u + uint32_t(lane)) * 4u,
                __float_as_uint(mc));
      // mc of every column to every lane through a warp-private shared row (instead of 32 shuffles)
      float mcv[32];
      const uint32_t mcrs =
          sb0 + C::kRedOff + 512u + uint32_t(warp) * 128u; // red(0, 1) + warp * 32 floats
      // the row holds mc itself, max(mc, -FLT_MAX) in one FMNMX (-FLT_MAX for a column without a
      // valid key, mc = -inf: its s are all -inf, so RN(RN(-inf c) + FLT_MAX) = -inf and p =
      // 2^-inf = +0, not the NaN of -inf - -inf)
      sts_u32(mcrs + uint32_t(lane) * 4u, __float_as_uint(fmaxf(mc, -3.402823466e38f)));
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 32; i += 4) {
        if (i >= kLiveCols) {
          mcv[i] = mcv[i + 1] = mcv[i + 2] = mcv[i + 3] = -INFINITY;
          continue;
        }
        const uint4 u4 = lds_128(mcrs + uint32_t(i) * 4u);
        const float4 v4 = make_float4(__uint_as_float(u4.x), __uint_as_float(u4.y),
                                      __uint_as_float(u4.z), __uint_as_float(u4.w));
        mcv[i] = v4.x;
        mcv[i + 1] = v4.y;
        mcv[i + 2] = v4.z;
        mcv[i + 3] = v4.w;
      }
      // no __syncwarp here: the row is rewritten only at the next tile, after this warp's later
      // __syncwarp() (before its P-ready arrival) and the WG0 barrier of that tile, which order
      // every lane's reads of it above before any lane's next write
      // the pairs' p in the whole-range kernel's form: per column t = RN(s c), then RN(t - mc) by
      // one FMUL2 and one FADD2 (the negation of mc is exact), p = ex2.approx.ftz.f32 of it (one
      // MUFU per value), P = cvt.rn.satfinite.e4m3x2.f32 of the FP32 pair. A masked value is s =
      // -inf (a valid one is finite and every live column's mc is finite; the row holds -FLT_MAX
      // for a column without a valid key): RN(-inf c) = -inf, minus the finite row value -inf, p =
      // +0, as that kernel's select. The pairs go in the order of the column sums' level 16
      // (xsum_l16: columns 2 k, 2 k + 1 with 8 + 2 k, 9 + 2 k for k < 4, then 16, 17 with 18, 19),
      // so the lane holds four p at a time; the codes of column pair i in half (i & 2) / 2 of word
      // i / 4 of the P^T row (the low half first for every word); columns 20..31 code 0.
      uint32_t w[8];
      w[5] = 0u;
      w[6] = 0u;
      w[7] = 0u;
      const bool h16 = (lane & 16) != 0;
      float a16[10]; // the column sums' level-16 partials (xsum_l16)
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        float2 pp[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = k < 4 ? 2 * k + 8 * h : 16 + 2 * h;
          const float2 t = __fmul2_rn(make_float2(s[i], s[i + 1]), make_float2(a.c, a.c));
          const float2 d = __fadd2_rn(t, make_float2(-mcv[i], -mcv[i + 1]));
          pp[h] = make_float2(tc_exp2(d.x), tc_exp2(d.y));
          const uint32_t pc = e4m3x2_from_f32(pp[h].x, pp[h].y);
          if ((i & 2) == 0)
            w[i >> 2] = pc;
          else
            w[i >> 2] |= pc << 16;
        }
        const float2 l16k = xsum_l16(pp[0], pp[1], h16);
        a16[2 * k] = l16k.x;
        a16[2 * k + 1] = l16k.y;
      }
      const uint32_t prow = pt + uint32_t(ch) * 4096u;
      sts_128(prow + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
      sts_128(prow + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
      if (ch ==
          C::kChunks -
              1) { // the warp's P^T rows of the tile, fenced to the async proxy: PV(j) may issue
        fence_proxy_async_smem();
        __syncwarp();
        if (lane == 0)
          mbar_arrive(sbar(kBPReady + b));
      }
      // the warp's column sums into buffer b's coefficient area (float [4][20]: the warp's row,
      // then the column; warp 0 stored the columns' mc at float [80 + col] above); WG1's
      // coefficient warp forms the merge coefficients and state from them after p_full
      // (merge_loop; the area is rewritten for tile j + kNB only after that tile's o_free wait
      // above, which follows WG1's reads). l's warp part: the FP32 sum over the warp's 32 keys of
      // the FP32 p above, in the whole-range kernel's tree over the 20 live columns (level 16 in
      // the exponent loop, xsum20_rest the rest; the even lanes end with columns 0..15, lanes 8 k
      // with column 16 + k). WG1 adds the four warps' parts in the order ((w0 + w1) + w2) + w3, as
      // that kernel. P^T's per-tile scale is mc of the tile's maximum.
      static_assert(kLiveCols == 20, "the column sums' two column groups");
      float l16, l4;
      xsum20_rest(a16, lane, l16, l4);
      // coef(b) float [20 warp + col]
      const uint32_t csum =
          sb0 + C::kCoefOff + uint32_t(b) * uint32_t(C::kNCol * 16) + uint32_t(warp) * 80u;
      if ((lane & 1) == 0) // column lane / 2
        sts_u32(csum + uint32_t(lane >> 1) * 4u, __float_as_uint(l16));
      if ((lane & 7) == 0) // column 16 + lane / 8
        sts_u32(csum + uint32_t(16 + (lane >> 3)) * 4u, __float_as_uint(l4));
    }
    // (no proxy fence here: the P^T rows were fenced before the P-ready arrival; the column sums
    // and mc are read by WG1 with generic loads after its p_full wait; no header is written: WG1
    // forms it from the plan)
    // the warp barrier orders every lane's stores that WG1 reads after p_full (the column sums of
    // the even lanes and lanes 8 k, warp 0's mc at float [80 + col] of coef(b); P^T is read by the
    // PV MMA, not by WG1) before lane 0's release arrival
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sbar(kBPFull + b));
  }
}

// WG1: one (dim, column pair) of the max-based merge with packed FP32 operations on the packed
// operands P = {a, a', b, b'} of the pair (merge_loop, cfp / cfq): acc = fma(b, pv, kFirst ? 0 :
// RN(acc a)) on the unnormalized PV of the pair (no per-tile 1 / l, no per-tile bf16 rounding).
template <bool kFirst>
__device__ __forceinline__ void merge_pair_c(float p0, float p1, float &a0, float &a1,
                                             const float4 &P) {
  const float2 m =
      kFirst ? make_float2(0.f, 0.f) : __fmul2_rn(make_float2(a0, a1), make_float2(P.x, P.y));
  const float2 r = __ffma2_rn(make_float2(P.z, P.w), make_float2(p0, p1), m);
  a0 = r.x;
  a1 = r.y;
}
// =====================================================================================================================
// WG1: merge (warps 4..7; quarter q = warp - 4; 128-B panel: dims 64 + 32 q + lane (M128) and 16 q
// + 8 (lane & 1) + (lane >> 2) (M64, 16x64b shape)).
// =====================================================================================================================
// The WG1 warp (quarter q) that forms the item's tile coefficients and merge state: warp 6
// (SM sub-partition 2, whose producer warp 10 issues the fewest TMA boxes per tile, 4 against 6);
// the choice sets which warp computes them, not their values.
constexpr int kCoefQ = 2;
template <class C>
__device__ void merge_loop(const ItemArgs &a, const Smem<C> &sm_in, uint32_t tmem, int warp,
                           int lane, int cta) {
  // the op scratch's shared base formed once and pinned in a register (an identity shuffle, opaque
  // to ptxas, as for WG0 and the producer), the loop's view of it rebuilt from that address: every
  // per-tile barrier, coefficient and state access below (Smem::bar / coef / cfp / cfq / ...)
  // then folds onto the pinned register instead of re-deriving the CTA's shared window (S2R
  // SR_CgaCtaId, then the adds) at every tile; the same addresses
  const Smem<C> sm{reinterpret_cast<uint8_t *>(__cvta_shared_to_generic(
                       size_t(__shfl_sync(0xffffffffu, smem_u32(sm_in.base), lane)))),
                   sm_in.ring};
  const int q = warp - 4;
  int *fl = sm.flags();
  // G = 1: the direct O-image epilogue (merge_direct) from the staged result
  const bool direct = a.G == 1;
  // G = 2: the result staged as at G = 1; the segment record (tagged) and the last arrival's merge
  // are deferred to all 12 warps (item_merge_deferred kind 3, seg_record_deferred; the arrival:
  // producer thread 32, producer_loop)
  const bool defer_seg = a.G == 2;
  // G <= 2 (staged): the FP32 accumulator [20][192], then the columns' lse (G = 2 only) and W
  float *stage_f = reinterpret_cast<float *>(sm.base + C::kStageOff);
  float *stage_lse = reinterpret_cast<float *>(sm.base + C::kStageOff + 20u * 192u * 4u);
  float *stage_w = stage_lse + C::kNCol;
  // the coefficient warp's (q == kCoefQ, lane = column < 20) merge state and, at an item's
  // last tile, its W and lse
  float st_m = -INFINITY, st_w = 0.f, fin_w = 0.f, fin_lse = -INFINITY;
  // the thread's running accumulator values (zeroed once: the CTA's one item)
  float acc_r[20], acc_r64[10];
#pragma unroll
  for (int i = 0; i < 20; ++i)
    acc_r[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 10; ++i)
    acc_r64[i] = 0.f;
  // the CTA's one item from its plan (the values softmax_loop derives: unit, segment, tile count;
  // published to the consumer warps by bar.sync 7 before ITEM), so each tile's header (flags kFirst
  // / kLast / kEnd, unit, segment) is formed here; WG0 stores no ItemHdr
  int lnt = 0, lunit = 0, lg = 0;
  int lt_b = -1, lt_unit = 0, lt_g = 0, lt_dm = 0, lt_cp = 0; // the item's last tile (below)
  if (cta < a.n_tokens * a.G) { // (an item-less CTA: lnt = 0, the end marker first)
    lunit = cta / a.G;
    lg = cta - lunit * a.G;
    int t0, t1;
    first_item_range<C>(a, cta, sm.prewords()[3], t0, t1);
    lnt = t1 > t0 ? t1 - t0 : 0;
  }
  for (uint32_t j = 0;; ++j) {
    const int b = int(j % uint32_t(C::kNB));
    mbar_wait(sm.bar(kBPFull + b), (j / uint32_t(C::kNB)) & 1u);
    ItemHdr hd;
    bool first, last;
    // the end / first / last predicates straight from the tile index and the plan's tile count
    // (the flags kEnd / kFirst / kLast, which no other reader of this loop uses)
    if (IA_COLD(int(j) >= lnt))
      break;
    first = j == 0u;
    last = int(j) == lnt - 1;
    hd.flags = 0;
    hd.unit = lunit;
    hd.g = lg;
    // the tile's merge coefficients and the column's merge state (the max-based merge): WG1 warp
    // 4 + kCoefQ, lane = column < 20, from the four WG0 warps' column sums and the column's mc in
    // buffer b's coefficient area (max-based online merge: state M = the largest mc of the item's
    // live tiles, W = sum over them of l 2^(mc - M); a tile with mc = -inf has no valid key and
    // leaves the state); into the pair-ordered copies, which the WG1 barrier publishes to the
    // other WG1 warps. Before the o_full wait, so it overlaps the PV MMA.
    if (q == kCoefQ && lane < 20) {
      // l: the four WG0 warps' FP32 parts of the column (softmax_loop) in the order
      // ((w0 + w1) + w2) + w3
      const float *cs = reinterpret_cast<const float *>(sm.coef(b));
      const float l =
          __fadd_rn(__fadd_rn(__fadd_rn(cs[lane], cs[20 + lane]), cs[40 + lane]), cs[60 + lane]);
      const float mc = cs[80 + lane];
      if (first) {
        st_m = -INFINITY;
        st_w = 0.f;
      }
      const bool dead = mc == -INFINITY;
      const float M0 = st_m, W0 = st_w;
      const float Mn = fmaxf(M0, mc);
      // ca uses 2^(M0 - Mn) only if M0 < Mn = mc, cb uses 2^(mc - Mn) only if mc < Mn = M0: one
      // exponential 2^(min(M0, mc) - Mn) serves both (the same argument and value; a dead tile,
      // mc = -inf, selects 1 / 0 without it)
      const float e1 = tc_exp2(__fsub_rn(fminf(M0, mc), Mn));
      const float ca = (dead || M0 == Mn) ? 1.f : e1;
      const float cb = dead ? 0.f : (mc == Mn ? 1.f : e1);
      const float Wn = __fadd_rn(__fmul_rn(W0, ca), __fmul_rn(l, cb));
      st_w = dead ? W0 : Wn;
      st_m = dead ? M0 : Mn;
      const float W = st_w;
      const int col = lane;
      // the packed merge operands of buffer b (cfp / cfq, 16 entries each inside the buffer's 32
      // float4): cfp(b)[p] = {a, a', b, b'} of the column pair (2 p, 2 p + 1), cfq(b)[2 k + cp] =
      // {a, a', b, b'} of the columns (4 k + cp, 4 k + 2 + cp): one 16-B load per column pair in
      // WG1 (the epilogues take the last tile's W from fin_w)
      float *cpw = reinterpret_cast<float *>(sm.cfp(b)) + (col >> 1) * 4 + (col & 1);
      cpw[0] = ca;
      cpw[2] = cb;
      float *cqw = reinterpret_cast<float *>(sm.cfq(b)) + ((col >> 2) * 2 + (col & 1)) * 4 +
                   ((col >> 1) & 1);
      cqw[0] = ca;
      cqw[2] = cb;
      if (last) {
        fin_w = W;
        if (!direct) // G = 1: merge_direct reads no lse (no segment record), so none is formed
          fin_lse = merged_lse(st_m, W);
      }
    }
    mbar_wait(sm.bar(kBOFull + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    // the tile's O^T loads are issued before the WG1 barrier that publishes the coefficients
    // and waited (tcgen05.wait::ld) after it, so their latency overlaps that barrier (warp 4 +
    // kCoefQ's coefficient block)
    float lo_t16[16], lo_t4[4], lo_pv64[10];
    const uint32_t o128 = tmem_at(tmem + C::tm_o128(b), q, 0u),
                   o64 = tmem_at(tmem + C::tm_o64(b), q, 0u);
    tmem_ld_x16(o128, lo_t16);
    tmem_ld_x4(o128 + 16u, lo_t4);
    tmem_ld_16x64b_x8(o64, lo_pv64);
    tmem_ld_16x64b_x2(o64 + 16u, lo_pv64 + 8);
    named_sync(kBarWg1, 128);
    // the running accumulator of the thread's (dim, live column) values stays in registers
    // (acc_r: dim 64 + 32 q + lane, columns 0..19; acc_r64: dim dm of the 16x64b shape, columns
    // 2 r + cp): per tile acc = fma(b, pv, first ? 0 : RN(acc a)) on the unnormalized PV
    // (merge_pair_c)
    static_assert(C::kNCol == 32, "the item's 32 columns");
    // (128-B panel: the M128 half holds dims 64..191, the M64 half dims 0..63)
    const int dm = 16 * q + 8 * (lane & 1) + (lane >> 2), cp = (lane >> 1) & 1;
    float pv[20], pv64[10];
    {
      tc_ld_wait(); // the O^T loads issued before the WG1 barrier above
#pragma unroll
      for (int i = 0; i < 16; ++i)
        pv[i] = lo_t16[i];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        pv[16 + i] = lo_t4[i];
#pragma unroll
      for (int i = 0; i < 10; ++i)
        pv64[i] = lo_pv64[i];
    }
    // the column pairs through packed FP32 operations (merge_pair_c: per value acc = fma(b, pv,
    // first ? 0 : RN(acc a)) on the unnormalized PV, the max-based merge; each half the scalar
    // form's IEEE operation), operands from the pair-ordered copies: dims 64..191 (M128) pairs
    // (i, i + 1), dims 0..63 (M64, 16x64b) pairs (2 r + cp, 2 r + 2 + cp) packed operands {a, a',
    // b, b'}: one 16-B load per pair
    const float4 *cpp = sm.cfp(b), *cqq = sm.cfq(b) + cp;
    // one copy of the merge for every tile (no first-tile copy: code size of the per-tile loop).
    // At an item's first tile acc_r / acc_r64 are +0 (zeroed once before the loop: the item phase
    // runs one item per CTA, so the loop's first tile is that item's first tile) and its rescale
    // coefficient a is finite (the coefficient warp's ca of the first tile: 1 for a dead column,
    // else ex2(-inf - mc) = +0), so RN(acc a) = +0 and the first tile gives acc = fma(b, pv, +0)
#pragma unroll
    for (int i = 0; i < 20; i += 2)
      merge_pair_c<false>(pv[i], pv[i + 1], acc_r[i], acc_r[i + 1], cpp[i >> 1]);
#pragma unroll
    for (int r = 0; r < 10; r += 2)
      merge_pair_c<false>(pv64[r], pv64[r + 1], acc_r64[r], acc_r64[r + 1], cqq[r]);
    // the item's last tile leaves the per-tile loop here: its staging, the columns' lse, the O^T
    // buffer's release and the epilogue flags follow the loop (lt_* below), so the tile loop's
    // code holds no last-tile block. The end marker's P-full phase (WG0's arrivals) is not
    // waited: no WG1 work follows it in this instance (one item per CTA), and WG0 makes those
    // arrivals before the CTA barrier that follows the roles
    if (IA_COLD(last)) {
      lt_b = b;
      lt_unit = hd.unit;
      lt_g = hd.g;
      lt_dm = dm;
      lt_cp = cp;
      break;
    }
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBOFree + b));
  }
  // the item's last tile, after the per-tile loop (lt_b >= 0: the CTA has an item; its last tile
  // left the loop above): G = 1: the FP32 accumulator and the columns' W staged; merge_direct
  // (the 8 consumer warps) forms the item's result bf16(div.rn(acc, W)) and codes the O image
  // from it (no segment record at G = 1). G = 2: the same staging; the tagged segment record of
  // bf16(div.rn(acc, W)) is written from it by seg_record_deferred (fin_w is the
  // coefficient warp's W of the column at the item's last tile, that the record values were formed
  // with). Then (G = 2) the columns' lse, the O^T buffer's release and the epilogue flags
  static_assert(kLayerSegMax <= 2, "the item's G = 1 / G = 2 epilogues");
  if (lt_b >= 0) {
    const int d128l = 64 + 32 * q + lane;
#pragma unroll
    for (int i = 0; i < 20; ++i)
      if (col_valid<C>(i, a.heads))
        stage_f[i * kVDim + d128l] = acc_r[i];
#pragma unroll
    for (int r = 0; r < 10; ++r)
      if (col_valid<C>(2 * r + lt_cp, a.heads))
        stage_f[(2 * r + lt_cp) * kVDim + lt_dm] = acc_r64[r];
    if (q == kCoefQ && col_valid<C>(lane, a.heads))
      stage_w[lane] = fin_w; // the coefficient warp's W of column lane at the item's last tile
    if (!direct) { // (G = 1: no lse is formed or staged; merge_direct does not read stage_lse)
      if (q == kCoefQ && col_valid<C>(lane, a.heads))
        stage_lse[lane] = fin_lse; // G = 2: staged for the record (seg_record_deferred)
    }
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBOFree + lt_b));
    if (q == 0 && lane == 0) {
      if (direct) {
        fl[3] = 1;
        fl[4] = lt_unit;
      } else if (defer_seg) {
        fl[3] = 3;
        fl[4] = lt_unit;
        fl[5] = lt_g;
      }
    }
  }
}

// One thread of the CTA after the ITEM phase (the caller: OPROJ's start): the CTA's
// failed item claim (its one arrival on the ticket line: N G <= kGrid, so no item lies beyond the
// static first round) and its selection ACK (the panel barrier arrival; the last of the call's
// kGrid arrivals releases ACK = the slot epoch to rank0, system scope). Every selection read of the
// CTA (its item's plan, item_preplan) precedes it through the phase boundaries.
__device__ __forceinline__ void item_claim_ack(const ItemArgs &a) {
  atomicAdd(a.ticket, 1u);
  __threadfence();
  const uint32_t before = atomicAdd(a.panel_barrier, 1u);
  if (panel_barrier_last(before, a.epoch) && a.selection_ack != nullptr) {
    fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(a.selection_ack), "r"(a.epoch)
                 : "memory");
  }
}
// =====================================================================================================================
// One CTA of the item phase. smem = the op scratch base, ring = the ring base (dynamic shared
// memory of the layer geometry). The caller provides a CTA-wide barrier after this returns on every
// thread before the TMEM is freed or reused (the layer kernel: OPROJ reuses the columns after the
// ITEM -> OPROJ boundary).
// =====================================================================================================================
template <class C>
__device__ void item_cta(const ItemArgs &a, uint8_t *smem, uint8_t *ring, uint32_t tmem, int cta,
                         int tid) {
  const Smem<C> sm{smem, ring};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < 4)
    softmax_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 8)
    merge_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 11)
    producer_loop<C>(a, sm, cta, tid - 256);
  else { // the whole warp, converged (one elected lane issues)
    const uint32_t nt = issuer_loop<C>(a, sm, tmem, cta);
    // issuer_drain waited the trailing slot releases (and o_full of the last tile) and
    // q_empty phases (each completes once its tile's / item's MMAs completed); with the commit
    // after the last PV also waited here, no MMA reads a panel or a Q^T buffer any more (the ring
    // slots and the op scratch panel are free for the next phase's bulk copies)
    if (nt > 0u) // the last PV's o_full commit (issuer_drain waited it and the panel_empty
                 // commits)
      mbar_wait(sm.bar(kBOFull + int((nt - 1u) % uint32_t(C::kNB))),
                ((nt - 1u) / uint32_t(C::kNB)) & 1u);
  }
  __syncwarp();
}
// G = 2 (tagged records, relaxed election), every thread of the CTA after item_cta and
// a CTA barrier (which orders WG1's staging stores before every reader): the item's segment record
// g_own written from the staged result (non-merger only) and, by the token's last arrival, the
// merge of its two records into its O image. Work items = (head slot, 16-dim chunk), 20 x 12 = 240,
// item gw * 20 + lane on lanes 0..19 of the 12 warps (one per lane).
//  (1) the arrival: producer thread 32's relaxed atomic on the token's kPvIn word (producer_loop,
//      after the item's last gather), its old value in fl[11], read here after item_cta and the CTA
//      barrier that follows it (an empty segment's: its producer group's, kind 4);
//  (2) the record (only when this CTA does not merge, fl[11] != G x use - 1): the chunk's 16 BF16
//      values bf16(div.rn(acc, W)) (merged_value, from the staged accumulator and W), the
//      column's lse and the check word as the chunk's four tagged records (seg_chunk_store:
//      records 0..2, fence.release.gpu, record 3);
//  (3) a CTA barrier; the last arrival only: seg_merge_item (the other segment's chunk: record 3
//      polled until its tag and check word are the call's, fence.acquire.gpu, records 0..2;
//      segment order; merge_step's coefficients on the widened BF16 values, then div.rn(acc, W) and
//      the one bf16 rounding; codes and scale bytes as merge_direct), the CTA barrier and thread
//      0's release arrival on kCntOImage (the records' lines are not discarded: a later call's
//      merger polls the same lines).
// One arrival per segment and call; the token's last arrival merges, in segment order (the merge
// tree depends on G only). Liveness: the merger waits only for the other segment's records, which
// that segment's CTA writes after its own roles and CTA barrier, with no wait on the merger (the
// producer's empty-segment path likewise). own_empty (kind 4): the CTA's segment had no tile; its
// producer group already made the arrival and stored the segment's tagged empty record, and won the
// election (producer_loop): only (3), with zero own values and lse -inf.
template <class C>
__device__ void seg_record_deferred(const ItemArgs &a, int unit, int g_own, bool own_empty,
                                    const float *stage_f, const float *stage_w,
                                    const float *stage_lse, int gw, int lane, int tid, int *fl) {
  constexpr int kChunks = kVDim / 16; // 12 chunks of 16 dims per head slot
  constexpr int kItems = ::m3ia::tp7m::region::kOImgHeads * kChunks; // 240
  constexpr int kPerWarp = 20;
  static_assert((kBlock / 32) * kPerWarp == kItems && kChunks % 2 == 0 && kPerWarp % 2 == 0,
                "one item per lane 0..19 of the CTA's 12 warps; a 32-dim group's chunks on lanes "
                "lane, lane ^ 1");
  // (1) the arrival: made by the producer group once its last gather was issued (producer_loop),
  //     its old value in fl[11] (stored before the CTA barrier that precedes this function); an
  //     empty segment's arrival is its producer group's (kind 4)
  uint32_t old = 0u;
  if (!own_empty && tid == 0)
    old = uint32_t(fl[11]);
  const int it = gw * kPerWarp + lane;
  const bool act = lane < kPerWarp;
  const int col = act ? it / kChunks : 0, q = act ? it - col * kChunks : 0;
  const bool live = act && col_valid<C>(col, a.heads);
  // the merger's first load of the other segment's record 3, issued ahead of its own values and
  // the CTA barrier so that its round trip overlaps them (fl[11], the producer group's early
  // election, is read by every thread: it was stored before the CTA barrier that precedes this
  // function; kind 4 merges); seg_merge_item polls on from it
  const bool merges = own_empty || uint32_t(fl[11]) == uint32_t(a.G) * a.use - 1u;
  uint64_t pub_lo = 0u, pub_hi = 0u;
  if (merges && live)
    seg_chunk_peek<C>(a, unit, 1 - g_own, col, q, pub_lo, pub_hi);
  // Use the same packed partial whether this CTA publishes it or merges it locally.
  uint32_t y[8] = {};
  if (live && !own_empty) {
    const float4 *src = reinterpret_cast<const float4 *>(stage_f + col * kVDim + 16 * q);
    // merged_value per value: div.rn(acc, W), +0 for W = 0
    const float W = stage_w[col];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = src[i];
      y[2 * i] = pack_bf16x2(merged_value(f.x, W), merged_value(f.y, W));
      y[2 * i + 1] = pack_bf16x2(merged_value(f.z, W), merged_value(f.w, W));
    }
    // the record only when this CTA does not merge (fl[11], the producer group's early election, is
    // read by every thread: it was stored before the CTA barrier that precedes this function): the
    // merger's own record has no reader (the other segment's CTA does not merge; a later call's
    // merger accepts a chunk only by that call's record 3)
    if (uint32_t(fl[11]) != uint32_t(a.G) * a.use - 1u) {
      uint32_t w[kSegChunkWords] = {};
#pragma unroll
      for (int j = 0; j < 8; ++j)
        w[j] = y[j];
      w[kSegLseWord] = __float_as_uint(stage_lse[col]);
      w[kSegCheckWord] = seg_check(seg_epoch<C>(a, col));
      seg_chunk_store<C>(a, unit, g_own, col, q, w);
    }
  }
  if (tid == 0)
    fl[6] = own_empty || old == uint32_t(a.G) * a.use - 1u;
  // (3)
  named_sync(0, kBlock);
  if (fl[6] == 0) // CTA-uniform: another segment's CTA merges
    return;
  seg_merge_item<C>(a, unit, g_own, col, q, act, live, y,
                    live && !own_empty ? stage_lse[col] : -INFINITY, pub_lo, pub_hi);
  // every thread stored its part of the token's image; each writer fences its generic stores to the
  // async proxy (the OPROJ units' bulk copies read the image) before the barrier that precedes the
  // release
  attn::fence_proxy_async_global();
  named_sync(0, kBlock);
  if (tid == 0)
    red_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
  // No discard of the two records' lines: a later call's merger polls these lines before their
  // writer rewrites them, so they must keep their stored contents (an older call's tags), never
  // indeterminate values.
}
// Every thread of the CTA after item_cta and a CTA barrier (which orders WG1's staging stores
// before every reader): the O image of the CTA's item recorded by WG1 (kind 1, G = 1: merge_direct
// from the staged result; kind 3, G = 2: seg_record_deferred - the tagged segment record
// (non-merger only; the arrival is producer thread 32's) from the staged result, the merge when
// last; kind 4, G = 2, recorded by the producer group for an empty segment that arrived last:
// seg_record_deferred's merge with an empty own segment) on all 12 warps (kind 1: the work items on
// the 8 consumer warps, every warp in the final barrier), ending with a CTA barrier and the release
// arrivals of merge_* by thread 0. At most one item per CTA in this instance.
template <class C> __device__ void item_merge_deferred(const ItemArgs &a, uint8_t *smem, int tid) {
  const Smem<C> sm{smem, nullptr};
  const int warp = tid >> 5, lane = tid & 31;
  const int *fl = sm.flags();
  const int kind = fl[3], unit = fl[4];
  if (kind == 1) {
    const float *stage_f = reinterpret_cast<const float *>(sm.base + C::kStageOff);
    const float *stage_lse =
        reinterpret_cast<const float *>(sm.base + C::kStageOff + 20u * 192u * 4u);
    merge_direct<C>(a, unit, stage_f, stage_lse + C::kNCol, stage_lse, warp, kConsumerWarps, lane,
                    0, kBlock, a.seg_cnt + unit);
  } else if (kind == 3 || kind == 4) { // G = 2: the tagged record from the stage (non-merger only;
                                       // the arrival is producer thread 32's), the merge when last
                                       // (seg_record_deferred); kind 4: the empty segment's last
                                       // arrival (arrival and record made by its producer group,
                                       // producer_loop): the merge only
    const float *stage_f = reinterpret_cast<const float *>(sm.base + C::kStageOff);
    const float *stage_lse =
        reinterpret_cast<const float *>(sm.base + C::kStageOff + 20u * 192u * 4u);
    seg_record_deferred<C>(a, unit, fl[5], kind == 4, stage_f, stage_lse + C::kNCol, stage_lse,
                           warp, lane, tid, sm.flags());
  }
}
// G = 1, an item CTA's 8 consumer warps only (ia_tp7m_item_phase.cuh phase_item): kind 1's
// merge_direct after the caller's consumer barrier (bar.sync 1, which orders WG1's staging stores
// and its flag words before every consumer thread's reads of them), with that consumer-thread
// barrier before the O-image release instead of a barrier of all 384 threads: the producer warps
// hold no merge_direct work item and write no O-image byte, so the release orders every image
// store. An item without tiles (WG1 sets no kind) has its O image and arrivals from the producer
// group in producer_loop: nothing here (fl[3] is read after the barrier, the same value on every
// thread).
template <class C>
__device__ void item_merge_direct_cons(const ItemArgs &a, uint8_t *smem, int tid) {
  const Smem<C> sm{smem, nullptr};
  const int *fl = sm.flags();
  if (fl[3] != 1)
    return;
  const int unit = fl[4];
  const float *stage_f = reinterpret_cast<const float *>(sm.base + C::kStageOff);
  const float *stage_lse =
      reinterpret_cast<const float *>(sm.base + C::kStageOff + 20u * 192u * 4u);
  merge_direct<C>(a, unit, stage_f, stage_lse + C::kNCol, stage_lse, tid >> 5, kConsumerWarps,
                  tid & 31, 1, kConsumerThreads, a.seg_cnt + unit);
}
// The item's setup, split by role at the PROJ -> QKFIN boundary (ia_tp7m_body.cuh): the consumer
// threads (tid 0..255, after their PROJ: every MMA that read the op scratch completed) write the
// flag word and the Q^T padding rows (zero, fenced to the async proxy), the producer threads (ptid
// 0..127; after their item plan and before named barrier 6, the item barriers lying above the plan)
// the item barriers: item barrier i by producer thread i (with its fence).
template <class C> __device__ void item_setup_cons(uint8_t *smem, int tid) {
  const Smem<C> sm{smem, nullptr};
  if (tid == 0) {
    sm.flags()[3] = 0;
  }
  for (int q = 0; q < C::kNQ; ++q) {
    uint8_t *qt = smem + C::kQtOff + uint32_t(q) * C::kQtBytes;
    for (int idx = tid; idx < C::kNCol * 16; idx += kConsumerThreads) {
      const int row = idx >> 4, c16 = idx & 15;
      *reinterpret_cast<uint4 *>(qt + qt_off(row, C::kNCol, c16)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_proxy_async_smem();
}
template <class C> __device__ void item_setup_bars(const ItemArgs &a, uint8_t *smem, int ptid) {
  const Smem<C> sm{smem, nullptr};
  static_assert(kBCount <= kProducerThreads, "one producer thread per item barrier");
  if (ptid < kBCount) {
    const uint32_t n = item_bar_count<C>(ptid, a.use_tma != 0, a.G <= 2);
    if (n != 0u)
      mbar_init(sm.bar(ptid), n);
    mbar_fence_init();
  }
  if (ptid == 0)
    mbar_fence_init();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
