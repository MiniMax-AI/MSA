#pragma once
// Transposed attention item of the multi-request TP7 attention (token item): columns = the 16 + ta
// <= 20 heads of one token (32 with zero rows); tiles = consecutive 8 entries of the token's
// selection list, in list order. This file holds what the layer kernel's wide item
// (ia_tp7m_item_wide.cuh) builds on: the panel and operand descriptors, the configuration CfgTLayer
// and its shared memory views, ItemArgs, the segment records and their lse table, the O image
// store, the token's segment merge (merge_segments_cta) and the TMA box load.
// The wide item's arithmetic, per tile t of 128 keys (8 blocks of 16 rows; at most 4 tiles per
// item):
//   S^T [key 128][col 32] = K . Q^T   tcgen05.mma kind::f8f6f4 (E4M3, FP32 in TMEM), M128 x N32 x
//                                     K256 (8 K32 steps); A = the K panel (K-major, 128-B swizzle),
//                                     B = Q^T (K-major, 128-B swizzle)
//   softmax per column (lane = key):  m = max over the live keys (selection, causal: key position
//                                     <= past + j), mc = RN(m c), p = ex2.approx.ftz.f32 of RN(RN(S
//                                     c) - mc) (FP32, the whole-range kernel's form), P = E4M3(p),
//                                     l = the FP32 sum of the FP32 p, live = l >= 0.5 (else l = 0,
//                                     mc = -inf)
//   O^T [dim][col] = V^T . P^T        V dims 64..191 one M128 MMA, V dims 0..63 one M64 MMA (lanes
//                                     0..15 of each quarter), 4 K32 steps, FP32 in TMEM; A = the
//                                     panel's value columns (MN-major, 128-B swizzle), B = P^T
//                                     (MN-major, 32-B swizzle)
//   tile merge (max-first, no per-tile normalization): M = the maximum of the live tiles' mc, w_t =
//                                     ex2.approx.ftz.f32(RN(mc_t - M)) (1 at the maximum, 0 for a
//                                     dead tile: the whole-range kernel's coefficient form); in
//                                     tile order W = RN(W + RN(l_t w_t)) and acc = fma.rn(w_t,
//                                     O^T_t, acc) on the unnormalized FP32 O^T; the item's result
//                                     is the BF16 segment record O = bf16(div.rn(acc, W)) (0 if W =
//                                     0) with lse = RN(M + log2f(W)) (-inf if W = 0)
// Segment merge: with G > 1 segments per token every item's result is the token's segment record g;
//   records 0..G-1 are merged once the token's counter reaches G x use, by the token's merger CTA
//   (dedicated_merge, every N of the layer kernel's instance) after its acquire poll
//   (ia_tp7m_item_phase.cuh, merge_segments_cta), max-first: Mx = the maximum of the G lse values,
//   w_g = ex2.approx.ftz.f32(RN(lse_g - Mx)) (1 at the maximum, 0 for a dead segment: the
//   whole-range kernel's coefficient form), W = RN(W + w_g) and acc = fma.rn(o_g, w_g, acc) in
//   segment order on the widened BF16 records o_g, O = bf16(div.rn(acc, W)) (merged_value, the
//   whole-range kernel's form). The max-first order is this copy's segment arithmetic. So the merge
//   tree depends on the partition and G only, never on placement or arrival order.
// Relation to the whole-range kernel (csrc/attn): this copy keeps its softmax probabilities and
// their column sums, its exponential instruction and the RN(x - M) form of its arguments, its final
// division and the RMS-norm statistics of the layer input and of the Q / K head rows. Inside the
// GPU every partial sum is FP32, and no accumulation chain is longer than the whole-range kernel's.
// The copy differs only where its Differences line says. Those differences are mathematically equal
// forms, so the whole-range kernel is this copy's reference within them, not a bitwise one.
// Differences: the Q / K projection's main-head chains run as two alternating sub-accumulators of
// 32 + 24 K32 steps and the tail-head chains as 8 + 8; the output projection's K halves of 10 or 9
// pages and 5 pages each run in two alternating sub-accumulators; the tiles' unnormalized PV values
// and the split segments are merged max-first (weights from the maximum, no running rescaling).
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list;
//              logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    every item stores BF16 O [192] and FP32 lse in slot pvin_off(tok, g, h) of the
//              head's arena, then arrives on the token's kCntPvIn word; once its G arrivals
//              are in, the token's merger CTA (dedicated_merge) merges the records max-first and
//              writes the token's O image (all 20 head slots: the heads past the rank's as zero
//              codes with scale byte 127), then one release arrival on kCntOImage word tok /
//              kOprojGroupTokens;
//   ACK        every CTA arrives once on the rank's panel barrier after its last selection read
//              (its failed claim); the last of the kGrid arrivals releases ACK = the slot epoch to
//              rank0 (system scope).
#include "ia_m3_quant.cuh"
#include "ia_tc_common.cuh"
#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace attn {
namespace tp7m {

// 16 main + up to kTailMaxHeads = 4 tail heads (batch_layout.h; MegaArgs::active_heads of the tail
// arguments, 0 .. 4)
constexpr int kHeadsMax =
    ::m3ia::kMaxHeads + ::m3ia::kTailMaxHeads; // 20: heads of an attention rank
static_assert(kHeadsMax == 20, "16 main + 4 tail heads at most");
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

// ---- panel (the 128-B swizzle) ----
// 128 key rows of 256 B in two 128-B column regions [128 rows][128 B], chunk c (< 8) of row R of a
// region at c ^ (R & 7) (the K pool's 128-B swizzled tensor map, MegaArgs::k_tmap[1]: two boxes
// {128 B, 16 rows} per block)
constexpr uint32_t kRegionBytes = uint32_t(kTileKeys) * 128u; // 16,384
constexpr uint32_t kPanelBytes = 2u * kRegionBytes;           // 32,768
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
// PV A: the value columns (K dims 64 .. 255 = V dims 0 .. 191) MN-major, 128-B swizzle (one 128-dim
// atom per M half: LBO = the region stride, unused; SBO = 8 keys x 128 B); r0 = 1: region 1 (K dims
// 128 .. 255 = V dims 64 .. 191, M128), r0 = 3: region 0 from byte 64 (K dims 64 .. 127 = V dims 0
// .. 63, M64, inside the 128-B atom); K32 step k (keys 32 k ..) at + 4,096 k. The wide item maps
// the M128 rows to V dims 64 .. 191 and the M64 rows to V dims 0 .. 63 (ia_tp7m_item_wide.cuh
// consumer_wide's record store).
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

// ---- item configuration ----
// kNCol columns, kNB pipeline buffers, kNQ Q^T buffers, kPanelSlots panels in flight (the four
// ring slots). The template arguments spell the one configuration of the layer kernel (CfgTLayer).
template <int kNCol_, int kNB_, bool kSharedSO_, int kNQ_, int kPanelSlots_, bool kUnion_,
          bool kLayer_ = false>
struct ItemCfg {
  static_assert(kNCol_ == 32 && kNB_ == 2 && !kSharedSO_ && kNQ_ == 2 && kPanelSlots_ == 4 &&
                    !kUnion_ && kLayer_,
                "the layer kernel's item configuration: 32 columns, two buffers, panels in the "
                "four ring slots");
  static constexpr int kNCol = kNCol_, kNB = kNB_, kNQ = kNQ_, kPanelSlots = kPanelSlots_;
  // op scratch map (offsets from the op scratch base; the panels are in the ring)
  static constexpr uint32_t kQtOff = 0u;
  static constexpr uint32_t kQtBytes = uint32_t(kNCol) * 256u;
  static constexpr uint32_t kPtOff = kQtOff + uint32_t(kNQ) * kQtBytes;
  static constexpr uint32_t kPtBytes = uint32_t(kNCol) * 128u;
  static constexpr uint32_t kRedOff =
      kPtOff + uint32_t(kNB) * kPtBytes;                // float [max|sum][2][4][32]
  static constexpr uint32_t kCoefOff = kRedOff + 2048u; // float4 [kNB][kNCol]: inv, a, b, W
  static constexpr uint32_t kLseOff =
      kCoefOff + uint32_t(kNB * kNCol) * 16u; // float [kNB][kNCol]: item lse at its last tile
  static constexpr uint32_t kHdrOff = kLseOff + uint32_t(kNB * kNCol) * 4u; // headers [kNB]
  static constexpr uint32_t kStateOff =
      kHdrOff + uint32_t(kNB) * 32u; // float M [kNCol], W [kNCol] (WG0 warp 0)
  static constexpr uint32_t kInfoOff = kStateOff + uint32_t(kNCol) * 8u; // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  static constexpr uint32_t kBarOff = kFlagOff + 64u;                           // mbarriers
  static constexpr uint32_t kPlanOff = kBarOff + 256u;
  // the item's block row addresses (u64) and block ids
  static constexpr uint32_t kPlanBytes = uint32_t(kSelMax) * 12u;
  // windows above the plan, reserved in the op scratch below kScratchEnd (the wide item's map
  // starts above it, ia_tp7m_item_wide.cuh wide::kPtOff): per warpgroup reductions [wg][max | sum |
  // mc][128] floats; per pair parity pp: inverses / lse [pp][tile][kNCol], coefficients float4
  // [pp][tile][kNCol], tile headers [pp][tile]
  static constexpr uint32_t kPairRedOff = (kPlanOff + kPlanBytes + 15u) & ~15u;
  static constexpr uint32_t kPairTinvOff = kPairRedOff + 2u * 3u * 128u * 4u;
  static constexpr uint32_t kPairTlseOff = kPairTinvOff + 2u * 2u * uint32_t(kNCol) * 4u;
  static constexpr uint32_t kPairCoefOff = kPairTlseOff + 2u * 2u * uint32_t(kNCol) * 4u;
  static constexpr uint32_t kPairHdrOff = kPairCoefOff + 2u * 2u * uint32_t(kNCol) * 16u;
  static constexpr uint32_t kPairEnd = kPairHdrOff + 2u * 2u * 32u;
  static constexpr uint32_t kScratchEnd = kPairEnd;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes,
                "item op scratch fits the 92 KiB op scratch");
};
using CfgTLayer = ItemCfg<32, 2, false, 2, 4, false, true>; // the layer kernel's token item

struct TileInfo { // 128 B: blk by producer threads pt < 8, the rest by pt 0, before a producer
                  // barrier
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
// Flag word (op scratch flags) of a deferred segment merge (-1: none): the wide item's setup clears
// it; every N of the instance merges on dedicated mergers, so no item phase reads it.
constexpr int kDeferredMergeFlag = 4;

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
  uint32_t *ticket;          // item claims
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
  // TMA gather of the panels: the K pool tensor map with the 128-B swizzle
  // (MegaArgs::k_tmap[1], a __grid_constant__ parameter; nullptr: not encoded for the call, the
  // cp.async gather)
  const void *k_tmap;
};

// ---- shared memory views ----
template <class C> struct Smem {
  uint8_t *base; // op scratch
  uint8_t *ring; // ring: the panels
  __device__ uint32_t panel_s(int slot) const {
    return smem_u32(ring) + uint32_t(slot) * kRingSlotBytes;
  }
  __device__ uint32_t qt_s(int q) const {
    return smem_u32(base + C::kQtOff) + uint32_t(q) * C::kQtBytes;
  }
  __device__ TileInfo *info(int slot) const {
    return reinterpret_cast<TileInfo *>(base + C::kInfoOff) + slot;
  }
  __device__ int *flags() const { return reinterpret_cast<int *>(base + C::kFlagOff); }
  __device__ uint32_t bar(int i) const { return smem_u32(base + C::kBarOff) + 8u * uint32_t(i); }
  __device__ const uint8_t **ent_addr() const {
    return reinterpret_cast<const uint8_t **>(base + C::kPlanOff);
  }
  __device__ int *ent_blk() const {
    return reinterpret_cast<int *>(base + C::kPlanOff + uint32_t(kSelMax) * 8u);
  }
};

__device__ __forceinline__ float merged_lse(float M, float W) {
  return W > 0.f ? __fadd_rn(M, log2f(W)) : -INFINITY; // RN(M + log2f(W))
}
// A merged value acc / W as div.rn (0 for W = 0, a dead column), the whole-range kernel's
// merged_value; log2f (not lg2.approx) in merged_lse.
__device__ __forceinline__ float merged_value(float acc, float W) {
  return W > 0.f ? __fdiv_rn(acc, W) : 0.f;
}

// Column = head; a column is valid for the token's heads.
template <class C> __device__ __forceinline__ bool col_valid(int col, int heads) {
  return col < heads;
}

// Each segment has one slot per head: BF16 O, an FP32 lse sector, then (in slot 0) the lse table.
constexpr int kLayerMainHeads = 16;
constexpr uint32_t kSegSlotBytes = uint32_t(arena::kAttnRecPerHead) * 16u;
constexpr uint32_t kSegLseOff = uint32_t(kVDim) * sizeof(uint16_t);
static_assert(arena::kSegSlots >= 8 && arena::kSegSlots <= arena::kMaxGlobalSplits &&
                  kLayerMainHeads == kMaxHeads,
              "one slot per segment and head");
// PV record slot `slot` of (token, column) in the head's arena
template <class C>
__device__ __forceinline__ uint8_t *seg_slot_at(const ItemArgs &a, int unit, int slot, int col) {
  return col < kLayerMainHeads ? a.pv_main + arena::pvin_off(unit, slot, col)
                               : a.pv_tail + arena::pvin_off(unit, slot, col - kLayerMainHeads);
}
template <class C>
__device__ __forceinline__ uint16_t *seg_o_at(const ItemArgs &a, int unit, int g, int col) {
  return reinterpret_cast<uint16_t *>(seg_slot_at<C>(a, unit, g, col));
}
// A segment record's lse as the whole 32-B sector that holds it (the lse word, then seven zero
// words over bytes kSegLseOff + 4 .. + 31 of the slot, which no reader uses): one 256-bit
// store, so that the sector is complete in L2 and the merger's lse load is served without a DRAM
// fill of a partially written sector
static_assert(
    kSegLseOff % 32u == 0u && kSegLseOff + 32u <= kSegSlotBytes,
    "the lse sector: 32-B aligned in the 256-B aligned slot, inside it (bytes 384 .. 415)");
__device__ __forceinline__ void st_lse_sector(float *p, float v) {
  const uint32_t z = 0u;
  asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(p),
               "r"(__float_as_uint(v)), "r"(z), "r"(z), "r"(z), "r"(z), "r"(z), "r"(z), "r"(z)
               : "memory");
}
template <class C>
__device__ __forceinline__ float *seg_lse_at(const ItemArgs &a, int unit, int g, int col) {
  return reinterpret_cast<float *>(seg_slot_at<C>(a, unit, g, col) + kSegLseOff);
}
// The (token, head) segment lse table of the layer kernel: segment g's lse is also stored as word g
// of the 32-B sector at kSegLseTabOff of segment 0's slot (bytes 416 .. 447: bytes that no
// other step writes or reads; segment 0's whole-sector lse store covers bytes 384 .. 415 only), by
// segment g's item (consumer warp 0's lane of the column, or the empty segment's
// producer thread of the column) next to its record's own lse sector, before the same consumer /
// producer barrier and the same release on the token's kCntPvIn word. The token merger
// (merge_segments_cta_g) then reads the G lse values of a head slot with one 32-B load of one line,
// after its acquire of the token's G arrivals, instead of one 4-B load per segment record from G
// lines (words g >= G of the table are not read; a G = 4 call writes words 4 .. 7 as -inf,
// st_lse_tab_seg). Each word has one writer per call (segment g's item, segment 0's item for words
// 4 .. 7 at G = 4), so the stores into the sector touch disjoint bytes.
constexpr uint32_t kSegLseTabOff = kSegLseOff + 32u;
static_assert(kSegLseTabOff % 32u == 0u && kSegLseTabOff + 32u <= kSegSlotBytes,
              "the lse table: one 32-B aligned sector (8 words, G <= 8) of segment 0's slot, "
              "past its lse sector");
static_assert(::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMin) <= 8 &&
                  ::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMax) <= 8,
              "the lse table holds G <= 8 words");
template <class C>
__device__ __forceinline__ float *seg_lse_tab_at(const ItemArgs &a, int unit, int g, int col) {
  return reinterpret_cast<float *>(seg_slot_at<C>(a, unit, 0, col) + kSegLseTabOff) + g;
}
__device__ __forceinline__ void st_lse_tab(float *p, float v) {
  asm volatile("st.global.b32 [%0], %1;" ::"l"(p), "r"(__float_as_uint(v)) : "memory");
}
// The table word of segment g, and from segment 0 at G = 4 also words 4 .. 7 (-inf, one 16-B store:
// no segment owns them at G = 4), so that every call writes the whole sector: a merger's first read
// of a sector whose bytes this call left partly unwritten needs a DRAM fill when the slot's lines
// have left L2, as in the model, where a slot is revisited after the other layers of its pool.
// Words 4 .. 7 are never read at G = 4 (the merger uses words 0 .. G - 1).
template <class C>
__device__ __forceinline__ void st_lse_tab_seg(const ItemArgs &a, int unit, int g, int col,
                                               float v) {
  float *tab = seg_lse_tab_at<C>(a, unit, 0, col);
  st_lse_tab(tab + g, v);
  if (g == 0 && a.G == 4) {
    const uint32_t ni = __float_as_uint(-INFINITY);
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" ::"l"(tab + 4), "r"(ni), "r"(ni), "r"(ni),
                 "r"(ni)
                 : "memory");
  }
}
constexpr int kSegLoadMax = 8; // G <= 8 (ia_tp7m_policy.h)
// every call of this instance has G = 4 or 8 (merge_segments_cta_g's specializations)
__host__ __device__ constexpr bool seg_counts_4_or_8(int n0, int n1) {
  for (int n = n0; n <= n1; n += 8)
    if (::m3ia::tp7m_policy::item_segments(n) != 4 && ::m3ia::tp7m_policy::item_segments(n) != 8)
      return false;
  return true;
}
static_assert(seg_counts_4_or_8(::m3ia::tp7m_policy::kNMin, ::m3ia::tp7m_policy::kNMax),
              "the dedicated merger's specializations cover every G of the instance");
// The merge stores dims 0 .. 191 of a head slot through oimg_store_hex alone. 2 lanes (lane bit 0)
// hold the 32 dims of one K32 group of (token, head), 16 adjacent dims each: lane hl < 12 of the
// half holds dims 16 hl .. 16 hl + 15 (p: their bf16 pairs in dim order), group hl / 2. The
// group's codes and scale byte (the MX exponent of the group's bf16 amax over its 32 dims, E4M3 of
// v 2^-e per element, satfinite, zero when e = -127): a lane
// stores its sixteen adjacent code bytes as one 16-B store (the 16 dims are one 16-B chunk of the
// image row: 192 h + 16 hl is a multiple of 16), the scale byte by the even lane. present = false:
// zero codes, scale byte 127. Every lane of the warp calls it (the amax shuffle stays inside the
// lane pair); lanes hl >= 12 store nothing.
__device__ __forceinline__ void oimg_store_hex(uint8_t *arena, int tok, int h, int hl,
                                               const uint32_t (&p)[8], bool present) {
  // the magnitude maximum of both halves at once (max.u16x2 of the |bf16| bit patterns, then the
  // larger half: the same value as the per-element maximum; NORM's form)
  uint32_t am2 = p[0] & 0x7fff7fffu;
#pragma unroll
  for (int k = 1; k < 8; ++k)
    asm("max.u16x2 %0, %0, %1;" : "+r"(am2) : "r"(p[k] & 0x7fff7fffu));
  uint32_t amax = max(am2 & 0xffffu, am2 >> 16);
  amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  if (hl >= 12)
    return;
  const int dim = 16 * hl;
  uint4 *code = reinterpret_cast<uint4 *>(arena + ::m3ia::tp7m::region::oimg_code_off(tok, h, dim));
  uint8_t *sf = arena + ::m3ia::tp7m::region::oimg_sf_off(tok, h, dim & ~31);
  if (present) {
    const int e = mx_exponent_bf16_value(__uint_as_float(amax << 16));
    // the products RN(v mul) as fma.rn.f32.bf16 of the packed halves (bit for bit RN(f32(v) mul)
    // of the unpacked values: e4m3x2_from_bf16x2_scaled), two E4M3 codes per conversion (each
    // element converted on its own)
    const uint32_t mulb = pack_bf16x2(mx_scale_mul(e), 0.f); // a power of two: exact in bf16
    uint32_t c[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      c[k] = e4m3x2_from_bf16x2_scaled(p[k], mulb);
    const uint32_t mask = qmx_payload_mask(e);
    *code = make_uint4((c[0] | (c[1] << 16)) & mask, (c[2] | (c[3] << 16)) & mask,
                       (c[4] | (c[5] << 16)) & mask, (c[6] | (c[7] << 16)) & mask);
    if ((hl & 1) == 0)
      *sf = uint8_t(mx_scale_byte(e));
  } else {
    *code = make_uint4(0u, 0u, 0u, 0u);
    if ((hl & 1) == 0)
      *sf = uint8_t(mx_scale_byte(0));
  }
  // The writing lane's own async-proxy fence of its O image stores (the OPROJ units read the image
  // with bulk copies), before the merge's barrier and the token's O-image release that follow every
  // call of this function; the readers make their own acquire and operand fence
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

static_assert(arena::kPvIn % 256 == 0 && (arena::kAttnRecPerHead * 16) % 256 == 0,
              "a segment record's BF16 O row is 256-B aligned (the merge's 256-bit loads and the "
              "item's 64-B row stores)");
// The dedicated merger's merge of token `unit` over the whole CTA (tid < kBlock), one 16-dim chunk
// per thread: thread t < 240 takes head slot col = t / 12 and chunk hl = t % 12 (dims 16 hl .. 16
// hl + 15), so the 20 slots x 12 chunks fill warps 0 .. 7 (warp 7 half) and every SM sub-partition
// issues the merge of at most two warps. Each thread loads its chunk of each of the G BF16 records
// (one predicated 256-bit load per chunk, 32 B) and the head slot's G lse values
// from its lse table (one predicated 256-bit load at kSegLseTabOff of segment 0's slot); the
// slots of no head load nothing (lse -inf: weight +0). The records are loaded kSegBatch at a time:
// at G = 4 together with the lse table, at G = 8 segments 0 .. 3 with the lse table and segments 4
// .. 7 once 0 .. 3 are accumulated (32 packed record registers per thread). Arithmetic: Mx = the
// maximum of lse_g over g < G, w_g = ex2.approx.ftz.f32(RN(lse_g - Mx)) (1 at the maximum, 0 for a
// dead segment); W = RN(W + w_g) and acc = fma.rn(o_g, w_g, acc) (f32x2 pairs) in segment order g
// = 0 .. G - 1, a segment of weight 0 (dead, or an empty segment whose O bytes are not written)
// skipped; per dim div.rn(acc, W) (merged_value), rounded to bf16 and coded into the O image
// (oimg_store_hex). Lane pairs (t, t
// ^ 1) lie in one slot (12 chunks per slot, an even count), as oimg_store_hex's amax exchange
// needs; threads 240 .. 255 run the code with no slot (hl = 12: no load, no store; they take part
// in the warp's shuffles). Warps 8 .. 11 only join the final barrier. merge_segments_cta_g is the
// merge body for a compile-time segment count kG (4 or 8: every call of this instance,
// static_assert seg_counts_4_or_8), so that a G = 4 call (B = 3 / 4) issues no predicated-off
// record loads, compares or weights of segments 4 .. 7.
constexpr int kSegBatch = 4; // records loaded together per thread
template <class C, int kG>
__device__ __forceinline__ void merge_segments_cta_g(const ItemArgs &a, int unit, int tid) {
  constexpr int kSlots = ::m3ia::tp7m::region::kOImgHeads; // 20
  constexpr int kChunks = kVDim / 16;                      // 12
  constexpr int kActive = kSlots * kChunks;                // 240
  static_assert(kG == 4 || kG == 8, "the instance's segment counts");
  static_assert(kG % kSegBatch == 0, "whole load batches");
  const bool act = tid < kActive;
  const int col = act ? tid / kChunks : 0, hl = act ? tid - (tid / kChunks) * kChunks : kChunks;
  const bool valid = act && col_valid<C>(col, a.heads);
  constexpr size_t kSegStride = arena::pvin_off(0, 1, 0) - arena::pvin_off(0, 0, 0);
  static_assert(arena::pvin_off(3, 5, 7) + kSegStride == arena::pvin_off(3, 6, 7) &&
                    arena::pvin_off(3, 0, 7) + size_t(kSegLoadMax - 1) * kSegStride ==
                        arena::pvin_off(3, 7, 7),
                "segment record g of a column at the first one + g x the slot stride");
  const uint8_t *so0 = reinterpret_cast<const uint8_t *>(seg_o_at<C>(a, unit, 0, col)) + 32 * hl;
  const uint8_t *tab = seg_slot_at<C>(a, unit, 0, col) + kSegLseTabOff;
  uint32_t ov[kSegBatch][8];
  float lse_v[kG];
  // One aligned sector holds the sixteen dimensions of the chunk.
  const auto load_rec = [&](int g, uint32_t(&o)[8]) {
    const uint8_t *so = so0 + size_t(g) * kSegStride;
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %9, 0;\n\t"
                 "@p ld.global.cg.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n\t}"
                 : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]), "=r"(o[5]),
                   "=r"(o[6]), "=r"(o[7])
                 : "l"(so), "r"(int(valid)));
  };
  // the G lse values of the head slot from its lse table (one 32-B sector of segment 0's
  // slot, written by the G items before their releases, which this thread acquired), issued with
  // the first batch's record loads; a thread without a slot loads nothing and keeps -inf (a dead
  // segment)
  {
    const float ninf = -INFINITY;
    uint32_t tw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      tw[k] = __float_as_uint(ninf);
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %9, 0;\n\t"
                 "@p ld.global.cg.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n\t}"
                 : "+r"(tw[0]), "+r"(tw[1]), "+r"(tw[2]), "+r"(tw[3]), "+r"(tw[4]), "+r"(tw[5]),
                   "+r"(tw[6]), "+r"(tw[7])
                 : "l"(tab), "r"(int(valid)));
#pragma unroll
    for (int g = 0; g < kG; ++g)
      lse_v[g] = __uint_as_float(tw[g]);
  }
#pragma unroll
  for (int j = 0; j < kSegBatch; ++j)
    load_rec(j, ov[j]);
  float Mx = -INFINITY;
#pragma unroll
  for (int g = 0; g < kG; ++g)
    Mx = fmaxf(Mx, lse_v[g]);
  float W = 0.f, acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i)
    acc[i] = 0.f;
  // The segment weights in FP32, the whole-range kernel's merge coefficient form: w_g =
  // ex2.approx.ftz.f32(RN(lse_g - Mx)), 1 for a segment at the maximum, 0 for a dead or unloaded
  // segment (lse -inf). Only the call's G segments' weights are formed.
  float wgs[kG];
#pragma unroll
  for (int g = 0; g < kG; ++g)
    wgs[g] =
        lse_v[g] == -INFINITY ? 0.f : (lse_v[g] == Mx ? 1.f : tc_exp2(__fsub_rn(lse_v[g], Mx)));
#pragma unroll
  for (int g = 0; g < kG; ++g)
    W = __fadd_rn(W, wgs[g]);
  // acc in segment order: batch b's records (segments b .. b + kSegBatch - 1), the next batch's
  // loads once this one is accumulated (its registers are free)
#pragma unroll
  for (int b = 0; b < kG; b += kSegBatch) {
    if (b > 0) {
#pragma unroll
      for (int j = 0; j < kSegBatch; ++j)
        load_rec(b + j, ov[j]);
    }
#pragma unroll
    for (int j = 0; j < kSegBatch; ++j) {
      const float wg = wgs[b + j];
      if (wg != 0.f) {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
          const uint32_t pair = ov[j][i / 2];
          const float2 r = ffma2_rn(make_float2(bf16_lo(pair), bf16_hi(pair)), make_float2(wg, wg),
                                    make_float2(acc[i], acc[i + 1]));
          acc[i] = r.x;
          acc[i + 1] = r.y;
        }
      }
    }
  }
  const int tok = unit;
  uint32_t pa[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    pa[k] = pack_bf16x2(merged_value(acc[2 * k], W), merged_value(acc[2 * k + 1], W));
  oimg_store_hex(a.pv_main, tok, col, hl, pa, valid);
}
template <class C>
__device__ void merge_segments_cta(const ItemArgs &a, int unit, int tid, int bar, int bar_threads) {
  constexpr int kSlots = ::m3ia::tp7m::region::kOImgHeads; // 20
  constexpr int kChunks = kVDim / 16;                      // 12
  constexpr int kActive = kSlots * kChunks;                // 240
  constexpr int kWarpsActive = (kActive + 31) / 32;        // 8
  static_assert(kChunks == 12 && kChunks % 2 == 0 && 32 * kWarpsActive <= kBlock &&
                    arena::kAlign % 32 == 0 && (arena::kPvIn % 32) == 0 &&
                    (arena::kAttnRecPerHead * 16) % 32 == 0 && kSegLoadMax <= 16,
                "12 chunks of 16 dims per head slot, pairs inside a slot; 32-B aligned records");
  if (tid < 32 * kWarpsActive) {
    // the body specialized on the call's G (item_segments(N): 8 at N = 16, 4 at N = 24 / 32)
    if (a.G == 8)
      merge_segments_cta_g<C, 8>(a, unit, tid);
    else if (a.G == 4)
      merge_segments_cta_g<C, 4>(a, unit, tid);
    else
      __trap();
  }
  // every thread of the CTA stored its part of the token's image
  named_sync(bar, bar_threads);
  if (tid == 0)
    red_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
}
// One thread: a 2-D TMA tile load of the tensor map at (c0, c1) into shared memory dst, completion
// on mbarrier bar, with an L2 cache-policy operand (the wide item's K gather passes
// l2_evict_first(): the gathered K blocks are streamed into the panels once per item, so their L2
// lines are marked as the first eviction candidates instead of displacing normal-priority lines)
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const void *tmap, int c0, int c1,
                                               uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(tmap)), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
               : "memory");
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
