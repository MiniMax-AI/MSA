#pragma once
// Transposed attention item of the multi-request TP7 attention (token item): columns = the heads
// of one token (at most kLayerHeadsMax = 20; 32 with zero rows); tiles = consecutive 8 entries of
// the token's selection list, in list order.
// Per tile of 128 keys (8 blocks of 16 rows):
//   S^T [key 128][col N] = K . Q^T tcgen05.mma kind::f8f6f4 (E4M3, FP32), M128 x N x K256 (8 K32
//                                      steps); A = the K panel (K-major, 64-B swizzle), B = Q^T
//                                      (K-major, 128-B swizzle)
//   softmax per column (WG0, the 20 live columns, softmax_loop), the whole-range kernel's form:
//     m = max over the valid keys (selection, causal: key position <= past + j), mc = RN(m c),
//     p = ex2.approx.ftz.f32(RN(RN(S c) - mc)) (0 for a masked key), P = the E4M3 code of the FP32
//     p (cvt.rn.satfinite.e4m3x2.f32); l = the FP32 sum over the tile's keys of the FP32 p
//     (xreduce32 over the warp's lanes in the order 16, 8, 4, 2, 1, then ((w0 + w1) + w2) + w3
//     over the four warps); live = mc != -inf (a valid key in the tile; its maximum's p is then
//     ex2(+0), so l >= 0.5)
//   O^T [dim][col] = V^T . P^T dims 0..127 one M128 MMA, dims 128..191 one M64 MMA (Layout F, lanes
//                                      0..15 of each quarter), 4 K32 steps; A = the panel's value
//                                      columns (MN-major, 64-B swizzle), B = P^T (MN-major, 32-B
//                                      swizzle)
// Merge, per column, in tile order (WG1, merge_loop_live: FP32 accumulators in registers, in the
// tile-maximum frame without a per-tile reciprocal or logarithm): state (M, W, acc); a live tile
// with Mn = max(M, mc), a = ex2.approx.ftz.f32(RN(M - Mn)) (1 if M = Mn) and c =
// ex2.approx.ftz.f32(RN(mc - Mn)) (1 if mc = Mn), the whole-range kernel's merge_step coefficients
// (the column's first live tile: a = 0, c = 1): W = fma(l, c, RN(W a)), acc = fma(c, O^T, RN(acc
// a)), M = Mn; a dead tile leaves the state (a = 1, c = 0). The item's result is its segment record
// g (G = item_segments(N) = 2 segments per token at every N of the instance): O_g =
// bf16(div.rn(acc, W)) (0 if W = 0), lse_g = RN(M + log2f(W)) (-inf if W = 0), the whole-range
// kernel's merged_value / merged_lse. The item of the token's segment 0 merges the G records in
// segment order (merge_step: the first live record sets M = lse, W = 1, acc = O_g; a later one with
// Mn = max(M, lse), a = ex2.approx.ftz.f32(RN(M - Mn)) (1 if M = Mn) and b =
// ex2.approx.ftz.f32(RN(lse - Mn)) (1 if lse = Mn): W = RN(RN(W a) + b), acc = fma(b, O_g, RN(acc
// a)); a record with lse = -inf is skipped), then rounds once, bf16(div.rn(acc, W)), and quantizes
// into the O image (MX: E4M3 codes and a UE8M0 scale per 32 dims). So the merge tree depends on G
// and the token's selection only, never on placement or arrival order. K partitions of the
// instance's projections (N = 40 .. 64; 8 K32 steps per 256-wide page; every partial is the FP32
// tensor-core accumulator, the partials added in FP32):
//   PROJ main (the 16 Q heads and the K head, 28 pages): four K splits of 7 pages (56 K32 steps
//     each) at every N, as the whole-range kernel splits, summed in split order ((s0 + s1) + s2) +
//     s3 (ia_tp7m_qkfin.cuh); one 128-token pass, MMA N = mma_n(N);
//   PROJ tail (tail heads, 28 pages): 14 K splits of 2 pages (16 K32 steps) at every N, summed in
//     split order;
//   OPROJ (the O image's 15 pages, one token group): per tile the K halves kh0 / kh1 = 8 / 7 pages
//     (64 / 56 K32 steps) at every N, the whole-range kernel's split (ia_tp7m_oproj.cuh
//     kOprojKh0Pages), v = RN(acc_kh0 + acc_kh1) in the kh = 0 unit's staged epilogue from the
//     kh = 1 unit's FP32 pair records; no whole-K, wide or promoted form.
// Relation to the whole-range kernel (csrc/attn): this copy keeps its softmax probabilities and
// their column sums, its exponential instruction and the RN(x - M) form of its arguments, its final
// division and the RMS-norm statistics of the layer input and of the Q / K head rows. Inside the
// GPU every partial sum is FP32, and no accumulation chain is longer than the longest chain of the
// same kind in the whole-range kernel (for the tile merge: one segment of 16 tiles). The copy
// differs only where its Differences line says. Those differences are mathematically equal forms,
// so the whole-range kernel is this copy's reference within them, not a bitwise one.
// Differences: a token's tiles form two segments of min(T, 10) and T - min(T, 10) tiles
// (seg_bound), where the whole-range kernel splits them 8 + 8 at these B; the tiles' unnormalized
// PV sums are merged in the tile-maximum frame, with no per-tile reciprocal or logarithm, where the
// whole-range kernel normalizes each tile (RN(O^T rcp.rn(l))) and merges in the log-sum-exp frame.
//
// Roles (384 threads): warps 0..3 = WG0 (softmax: lane = key, warp = key quarter); warps 4..7 = WG1
// (merge: lane = dim, warp = dim quarter; the running accumulator in tensor memory, in registers on
// the layer's live-column path); warps 8..10 = the producer group (96 threads: item claim, plan,
// Q^T loads, panel gathers, K8 injection); warp 11 = the MMA issuer (lane 0; the layer's
// live-column path: the whole warp, an elected lane issuing, issuer_loop_warp, the QKs only;
// elected lanes of WG1 warps 6 (M128 half) and 7 (M64 half) issue each PV after the tile's p_full).
// A warp that executes .sync.aligned tcgen05 instructions never holds a single-thread loop at the
// same time.
//
// Pipelines (phases derived from counts, every waiter at most one phase behind):
//   panel_full[s] / panel_empty[s]   producer -> issuer, WG0 (tile info) / the slot's release:
//                                    issuer commit after the tile's PV (layer live-column path:
//                                    kPanelEmptyLayerArrivals = WG0's four warps (after their
//                                    tile-info reads; a static-item tile, which WG0 reads from the
//                                    item's plan and not from the tile info: after its s_full wait)
//                                    and the issuer after its tile-info reads, the issuer's commit
//                                    after the tile's QK and WG1 warps 6 and 7's commits after the
//                                    tile's PV halves)
//   q_full[q] / q_empty[q]           producer -> issuer / issuer commit after the item's last QK
//                                    (layer: the CTA's static item's Q^T is filled by WG0 + WG1,
//                                    whose 256 threads arrive on q_full[1], kBQFullWg1, unused
//                                    otherwise since kNQ = 1; that item's tiles carry kQByWg1 in
//                                    qb)
//   s_full[b] / s_free[b]            issuer commit after QK (layer live-column path: also each WG1
//                                    warp once it read out buffer b of tile j - kNB,
//                                    kSFullLayerArrivals) / WG0 after its S^T loads
//   p_full[b]                        WG0 (P^T, coefficients, item header) -> issuer, WG1 (layer:
//                                    WG1 warps 6, 7 issue PV)
//   l_full[b]                        layer live-column path: WG0 (its column sums of p, after
//                                    p_full) -> WG1 warp 5 (the running sum W)
//   o_full[b] / o_free[b]            issuer (layer: WG1 warps 6, 7, two arrivals) commit after PV /
//                                    WG1 after its O^T loads and accumulator stores
// WG0 writes buffer b of tile j only after o_free of tile j - kNB (layer live-column path: after
// s_full(j), which counts WG1's arrivals for tile j - kNB; o_free is waited there by the end marker
// only), so P^T and the coefficients are never overwritten under a reader.
//
// Named barriers: 3 = WG0 (128 threads), 4 = WG1 (128), 5 = producer group (96), 6 = WG0 + WG1
// (256; layer live-column path: kBarMrg, the item's end and the token's segment merge on both
// warpgroups).
//
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list;
//              logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    the item of a token's segment g > 0 (or an empty segment) writes its result as
//              segment record g in kPvIn (main heads in the main arena, tail heads h - 16 in the
//              tail arena) as self-validating 16-B records: 48 value records (seg_rec_at: four BF16
//              dims, the slot epoch e, rec_tag(e)) at pvin_off(tok, g, h) and one lse record
//              (seg_lse_at: FP32 lse, e, kSegLseMagic,
//              rec_tag(e)) at pvin_off(tok, 4 + g, h), staged by WG1 in the first op-scratch panel
//              and stored as whole records; every item makes one relaxed arrival on the token's
//              kCntPvIn word (G per token and call; nothing waits on it);
//              the item of the token's segment 0 keeps its BF16 result in a shared memory stash (it
//              writes no record: nothing reads segment 0's) and merges (its own segment from the
//              stash, the others' records polled until their epoch and tag words are the call's) in
//              segment order, writes the token's O image (all 20 head slots: the heads past the
//              rank's as zero codes with scale byte 127), then one release arrival on kCntOImage
//              word tok / kOprojGroupTokens (red.async.release.gpu);
//   ACK        every CTA arrives once on the rank's panel barrier after its last selection read;
//              the layer kernel makes the arrival after ITEM, at OPROJ's start, by consumer thread
//              kLateReleaseTid (ia_tp7m_oproj_phase.cuh selection_ack_arrive); the last of the
//              kGrid arrivals releases ACK = the slot epoch to rank0 (system scope).
#include "ia_m3_quant.cuh"

#include <type_traits>

#include "ia_tc_common.cuh"
#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace attn {
namespace tp7m {

constexpr int kTokPerReq = 8;  // tokens of a request
constexpr int kBlockRows = 16; // keys of a block
constexpr int kTileBlocks = 8; // blocks of a tile
constexpr int kTileKeys = kTileBlocks * kBlockRows; // 128
constexpr int kSelMax = 128;                        // selection entries of a token
constexpr int kTokTilesMax = kSelMax / kTileBlocks; // 16
// The ITEM split of a token's tiles between its two segments (G = item_segments(N) = 2 at every N
// of the instance: the static_assert after kMergeGMax). Segment g < 2 runs the tiles
// [seg_bound(g, T), seg_bound(g + 1, T)) of the token's T = ntile_all selected tiles (tile indices
// are absolute: the plan's block ids, the K8-injection bits and the first / last flags index the
// token's whole selection). The merger, segment 0, takes the first min(T, kTokTilesMax / 2 +
// kMergerExtraTiles) tiles (10 of a full selection) and segment 1 the rest (6 of a full
// selection), so that segment 1's records (its partial softmax values and lse, stored after its
// last tile) reach the merger while it still runs its own tiles. The bounds depend only on the
// segment index and the token's own tile count T, never on B, N or another token, and every tile
// is in exactly one segment: a token's segment partials and their merge are a function of its own
// selection.
constexpr int kMergerExtraTiles = 2;
static_assert(kTokTilesMax % 2 == 0 && kTokTilesMax / 2 + kMergerExtraTiles < kTokTilesMax,
              "the merger's segment of a full selection leaves segment 1 a nonempty range");
__device__ __forceinline__ int seg_bound(int b, int ntile_all) {
  const int e = b == 1 ? kTokTilesMax / 2 + kMergerExtraTiles : b * (kTokTilesMax / 2);
  return e < ntile_all ? e : ntile_all;
}
constexpr int kKDim = 256;
constexpr int kVDim = 192;
constexpr int kProdThreads = 96;
constexpr int kBarWg0 = 3, kBarWg1 = 4, kBarProd = 5;
// layer live-column path: WG0 and WG1 (256 threads) at the end of every item: the segment merge of
// the token's last arrival runs on both warpgroups (two tasks per thread)
constexpr int kBarMrg = 6;

// ---- panel: 128 key rows of 256 B in four 64-B column regions [128 rows][64 B], chunk c of row R
//   at c ^ ((R >> 1) & 3)
constexpr uint32_t kRegionBytes = uint32_t(kTileKeys) * 64u; // 8,192
constexpr uint32_t kPanelBytes = 4u * kRegionBytes;          // 32,768
__host__ __device__ constexpr uint32_t panel_off(int R, int c16) {
  return uint32_t(c16 >> 2) * kRegionBytes + uint32_t(R) * 64u +
         uint32_t(((c16 & 3) ^ ((R >> 1) & 3)) << 4);
}
// Shared memory descriptor: start, LBO, SBO (bytes), fixed 0b001 at bits 46-48, swizzle mode (2 =
// 128 B, 4 = 64 B, 6 = 32 B).
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo,
                                          uint32_t mode) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo >> 4) & 0x3FFFu) << 16) |
         (uint64_t((sbo >> 4) & 0x3FFFu) << 32) | (uint64_t(1) << 46) | (uint64_t(mode) << 61);
}
// The descriptor of addr + off from the descriptor d of addr (off a multiple of 16; shared
// addresses are below 256 KiB, so the 14-bit start field (addr >> 4) never carries into the LBO
// field): sdesc(addr + off, ...) == desc_add(d, off).
__device__ __forceinline__ uint64_t desc_add(uint64_t d, uint32_t off) {
  return d + uint64_t(off >> 4);
}
// QK A: the panel K-major, 64-B swizzle (SBO = 8 rows x 64 B); K32 step k at region k >> 1, + 32 B
// for odd k.
__device__ __forceinline__ uint64_t desc_k_panel(uint32_t panel_s, int k) {
  return sdesc(panel_s + uint32_t(k >> 1) * kRegionBytes + uint32_t(k & 1) * 32u, 16u, 512u, 4u);
}
// PV A: the value columns MN-major, 64-B swizzle (LBO = the region stride between 64-dim atoms, SBO
// = 8 keys x 64 B); region r0 = 1 (dims 0..127, M128) or 3 (dims 128..191, M64); K32 step k (keys
// 32 k ..) at + 2,048 k.
__device__ __forceinline__ uint64_t desc_v_panel(uint32_t panel_s, int r0, int k) {
  return sdesc(panel_s + uint32_t(r0) * kRegionBytes + uint32_t(k) * 2048u, kRegionBytes, 512u, 4u);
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
__device__ __forceinline__ void mma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                       bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(uint32_t(acc))
               : "memory");
}

// ---- item configuration ----
// kNCol columns, kNB pipeline buffers, kNQ Q^T buffers, kPanelSlots panels in flight (the four ring
// slots and two op scratch panels at kXPanelOff). The template arguments spell the one
// configuration of the layer kernel (CfgTLayer).
template <int kNCol_, int kNB_, bool kSharedSO_, int kNQ_, int kPanelSlots_, bool kUnion_,
          bool kLayer_ = false>
struct ItemCfg {
  static_assert(kNCol_ == 32 && kNB_ == 2 && !kSharedSO_ && kNQ_ == 1 && kPanelSlots_ == 6 &&
                    !kUnion_ && kLayer_,
                "the layer kernel's item configuration: 32 columns, two buffers, one Q^T buffer, "
                "panels in the four ring slots and two op scratch panels");
  static constexpr int kNCol = kNCol_, kNB = kNB_, kNQ = kNQ_, kPanelSlots = kPanelSlots_;
  static constexpr int kChunks = kNCol / 32;
  // tensor memory columns
  static constexpr uint32_t kTmS0 = 0;
  static constexpr uint32_t kTmO1280 = uint32_t(kNB * kNCol);           // O^T dims 0..127, buffer 0
  static constexpr uint32_t kTmO640 = kTmO1280 + uint32_t(kNB * kNCol); // O^T dims 128..191
  static constexpr uint32_t kTmAcc128 = kTmO640 + uint32_t(kNB * kNCol);
  static constexpr uint32_t kTmAcc64 = kTmAcc128 + uint32_t(kNCol);
  static constexpr uint32_t kTmEnd = kTmAcc64 + uint32_t(kNCol);
  static_assert(kTmEnd <= kTcTmemCols, "item tensor memory");
  __device__ static __forceinline__ uint32_t tm_s(int b) { return kTmS0 + uint32_t(b * kNCol); }
  __device__ static __forceinline__ uint32_t tm_o128(int b) {
    return kTmO1280 + uint32_t(b * kNCol);
  }
  __device__ static __forceinline__ uint32_t tm_o64(int b) { return kTmO640 + uint32_t(b * kNCol); }
  // op scratch map (offsets from the op scratch base; the first four panels are in the ring)
  static constexpr uint32_t kQtOff = 0u;
  static constexpr uint32_t kQtBytes = uint32_t(kNCol) * 256u;
  static constexpr uint32_t kPtOff = kQtOff + uint32_t(kNQ) * kQtBytes;
  static constexpr uint32_t kPtBytes = uint32_t(kNCol) * 128u;
  static constexpr uint32_t kRedOff =
      kPtOff + uint32_t(kNB) * kPtBytes;                // float [max|sum|mc][2][4][32]
  static constexpr uint32_t kCoefOff = kRedOff + 3072u; // float4 [kNB][kNCol]: inv, a, b, W
  static constexpr uint32_t kLseOff =
      kCoefOff + uint32_t(kNB * kNCol) * 16u; // float [kNB][kNCol]: item lse at its last tile
  static constexpr uint32_t kHdrOff = kLseOff + uint32_t(kNB * kNCol) * 4u; // ItemHdr [kNB]
  static constexpr uint32_t kStateOff =
      kHdrOff + uint32_t(kNB) * 32u; // float M [kNCol], W [kNCol] (WG0 warp 0)
  static constexpr uint32_t kInfoOff = kStateOff + uint32_t(kNCol) * 8u; // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  static constexpr uint32_t kBarOff = kFlagOff + 64u;                           // mbarriers
  // The plan: in the layer kernel above the unit engine's op scratch and the op scratch panels
  // (kLayerPlanOff = 88,064 >= unit_geom::kScratchEnd = 87,040 and = kXPanelEnd, checked in
  // ia_tp7m_item_phase.cuh), bytes no phase before OPROJ uses, so the static item's plan can be
  // made at the end of PROJ (phase_item_preplan) and read in QKFIN and ITEM.
  static constexpr uint32_t kLayerPlanOff =
      88064u; // unit_geom::kScratchEnd rounded up past the op scratch panels
  static constexpr uint32_t kBarBytes = 320u; // the item barriers (kBCount x 8 B)
  static constexpr uint32_t kPlanOff = kLayerPlanOff;
  // the item's block row addresses (u64) and block ids
  static constexpr uint32_t kPlanBytes = uint32_t(kSelMax) * 12u;
  // int [4] after the plan: the K8-injection tile mask, the selection header words w0, w1, w2
  static constexpr uint32_t kPlanFlagBytes = 16u;
  static constexpr uint32_t kPlanEnd = kPlanOff + kPlanBytes + kPlanFlagBytes;
  static constexpr uint32_t kScratchEnd = kBarOff + kBarBytes;
  // the panel slots past the four ring slots (layer, kPanelSlots 6): in the op scratch above the
  // item's scratch (the second of them covers the unit engine's compact barriers, kCBarOff, which
  // OPROJ's set therefore initializes at ITEM's end, and the unit staging; the layer's plan lies
  // above them, kLayerPlanOff)
  static constexpr int kRingPanels = 4;
  static constexpr uint32_t kXPanelOff = (kScratchEnd + 1023u) / 1024u * 1024u;
  static constexpr uint32_t kXPanelEnd =
      kXPanelOff + uint32_t(kPanelSlots > 4 ? kPanelSlots - 4 : 0) * kPanelBytes;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes,
                "item op scratch fits the 92 KiB op scratch");
};
// the layer kernel's token item: one Q^T buffer (one item per CTA), panels in the four ring slots
// and two op scratch panels
using CfgTLayer = ItemCfg<32, 2, false, 1, 6, false, true>;

// barrier indices (8 B each at kBarOff)
constexpr int kPanelSlotsMax = 6; // barriers per panel slot kind (the layer's six slots)
constexpr int kBPanelFull = 0, kBPanelEmpty = kPanelSlotsMax, kBQFull = 2 * kPanelSlotsMax,
              kBQEmpty = kBQFull + 2, kBSFull = kBQEmpty + 2, kBSFree = kBSFull + 2,
              kBPFull = kBSFree + 2, kBOFull = kBPFull + 2, kBOFree = kBOFull + 2,
              kBLFull = kBOFree + 2, kBCoefFull = kBLFull + 2, kBCount = kBCoefFull + 2;
static_assert(kBCount * 8 <= 320, "the item barriers fit their 320-B region (ItemCfg::kBarBytes)");
// l_full[b] (layer live-column path, count 4): lane 0 of each WG0 warp once the warp's column sums
// of p of tile j are in red(1, b) (after its p_full arrival, behind the warp barrier that follows
// every lane's store); every lane of WG1 warp 5 waits it before it reads them (kBCount = 30,
// ia_tp7m_item_phase.cuh)
// coef_full[b] (layer live-column path, count 1): WG1 warp 5's coefficients of tile j in sm.coef(b)
// (the column pairs' {a, a, c, c}, at the item's last tile also W and lse), released by its
// lane 0 behind the warp barrier that follows every lane's stores; every lane of WG1 warps 4, 6 and
// 7 waits it before its coefficient loads

struct TileInfo { // 128 B, written by producer thread 0 before its arrival on panel_full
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

// ---- inputs and outputs (ia_tp7m_item_phase.cuh item_args) ----
struct ItemArgs {
  int n_tokens, n_req, heads, G;
  uint32_t use;    // call count of these counters (targets = arrivals per call x use)
  float c;         // RN(scale log2 e)
  const int *past; // [B]
  const int *btab; // [B][bt_pitch] physical page per 32 blocks
  int bt_pitch;
  const uint8_t *kpool;  // [pages][32 blocks][16 rows][256 B]
  const uint8_t *zero16; // 16 readable bytes (address operand of zero-filled copies)
  uint32_t *seg_cnt;     // [N]: the kCntPvIn word of each token
  uint32_t *ticket;      // item claims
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
};

// ---- layer token item: the 20 leading columns (heads <= kLayerHeadsMax = 20: the 16 main heads
//   and the ABI's 0 .. 4 tail heads, MegaArgs::active_heads <= kTailMaxHeads; columns >= heads and
//   >= 20 are padding) ----
constexpr int kLiveCols = 20;
// The layer item's heads at most (the ABI's declared range of active_heads is the domain): column
// 19 is a head on a rank with four tail heads.
constexpr int kLayerHeadsMax = kMaxHeads + kTailMaxHeads;
// The MMA N of the layer item's QK: 24 columns (>= kLiveCols) instead of kNCol = 32: Q^T rows 0..23
// (K-major B), S^T columns 0..23 of the buffer; every column the softmax reads (0..19) is computed
// from the same operands in the same order (bitwise). PTX ISA tcgen05.mma Table 39: kind::f8f6f4,
// cta_group::1, dense, M = 64 / 128, N = 8 .. 256 in steps of 8 (the step-16 rule of Table 52 is
// for 8-bit operands with transpose B only; this B is K-major). The PVs use N = kNCol: their B
// operand P^T is MN-major (transpose B), where Table 52 requires N in steps of 16.
constexpr int kLiveNMma = 24;
static_assert(kLiveNMma % 8 == 0 && kLiveNMma >= kLiveCols,
              "the item MMAs' N covers the live columns");
static_assert(
    kLayerHeadsMax <= kLiveCols && kLayerHeadsMax == kLiveCols,
    "every head column of the layer item is below column 20 (column 19: the fourth tail head)");
// The layer token item's live-column path (softmax and merge): WG0 publishes P^T and mc (lse(b)
// slots) with its p_full arrival, then the column sums (red(1, b)) with l_full; WG1 warp 5 (lanes <
// 20) forms the tile's coefficients and keeps the running state, the other WG1 warps read the
// coefficients (coef_full).
template <class C> constexpr bool live_cols_path() { return C::kChunks == 1 && C::kNCol == 32; }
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
// 32x32b tensor memory loads / stores of 4 columns (register i = column + i).
__device__ __forceinline__ void tmem_ld_x4(uint32_t taddr, float (&r)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])
               : "r"(taddr));
}

// 16x32bx2 tensor memory loads: threads 0..15 read TMEM lanes base + t at columns c .. c + W - 1,
// threads 16..31 the same 16 lanes at columns c + kSplit .. (register i = column + i).
template <int W, int kSplit>
__device__ __forceinline__ void tmem_ld_16x2(uint32_t taddr, float (&r)[W]) {
  if constexpr (W == 8) {
    asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]),
                   "=f"(r[6]), "=f"(r[7])
                 : "r"(taddr), "n"(kSplit));
  } else {
    static_assert(W == 2, "x8 or x2");
    asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x2.b32 {%0,%1}, [%2], %3;"
                 : "=f"(r[0]), "=f"(r[1])
                 : "r"(taddr), "n"(kSplit));
  }
}

// ---- shared memory views ----
template <class C> struct Smem {
  uint8_t *base; // op scratch
  uint8_t *ring; // ring (panel slots 0 .. kRingPanels - 1)
  // the shared-window addresses of base and ring, converted once per thread when the view is made:
  // the per-tile shared addresses below (barriers, P^T / Q^T buffers, panels) are these plus
  // constants, instead of a generic-to-shared conversion (S2UR SR_CgaCtaId and its shift / add)
  // that ptxas would re-materialize in every tile of the role loops (the softmax, merge, issuer and
  // producer loops)
  uint32_t sbase, sring;
  __device__ __forceinline__ Smem(uint8_t *b, uint8_t *r)
      : base(smem_generic(smem_u32(b))), ring(r != nullptr ? smem_generic(smem_u32(r)) : nullptr),
        sbase(smem_u32(b)), sring(r != nullptr ? smem_u32(r) : 0u) {}
  __device__ uint32_t panel_s(int slot) const {
    return slot < C::kRingPanels
               ? sring + uint32_t(slot) * kRingSlotBytes
               : sbase + C::kXPanelOff + uint32_t(slot - C::kRingPanels) * kPanelBytes;
  }
  __device__ uint32_t qt_s(int q) const { return sbase + C::kQtOff + uint32_t(q) * C::kQtBytes; }
  __device__ uint32_t pt_s(int b) const { return sbase + C::kPtOff + uint32_t(b) * C::kPtBytes; }
  __device__ float *red(int kind, int buf) const {
    return reinterpret_cast<float *>(base + C::kRedOff) + (kind * 2 + buf) * 128;
  }
  __device__ float4 *coef(int b) const {
    return reinterpret_cast<float4 *>(base + C::kCoefOff) + b * C::kNCol;
  }
  __device__ float *lse(int b) const {
    return reinterpret_cast<float *>(base + C::kLseOff) + b * C::kNCol;
  }
  __device__ ItemHdr *hdr(int b) const {
    return reinterpret_cast<ItemHdr *>(base + C::kHdrOff) + b;
  }
  __device__ TileInfo *info(int slot) const {
    return reinterpret_cast<TileInfo *>(base + C::kInfoOff) + slot;
  }
  __device__ int *flags() const { return reinterpret_cast<int *>(base + C::kFlagOff); }
  __device__ uint32_t bar(int i) const { return sbase + C::kBarOff + 8u * uint32_t(i); }
  __device__ const uint8_t **ent_addr() const {
    return reinterpret_cast<const uint8_t **>(base + C::kPlanOff);
  }
  __device__ int *ent_blk() const {
    return reinterpret_cast<int *>(base + C::kPlanOff + uint32_t(kSelMax) * 8u);
  }
  // the plan's words: [0] the K8-injection tiles (bit = tile), [1..3] the selection header words
  // w0, w1, w2
  __device__ int *plan_fl() const {
    return reinterpret_cast<int *>(base + C::kPlanOff + C::kPlanBytes);
  }
};

// The arrival count of item barrier i (one barrier per thread, set up in QKFIN by
// ia_tp7m_item_phase.cuh phase_item_plan).
// panel_empty[s] of the layer's live-column path: the explicit consumer-release edges of a tile's
// slot (its tile info and its panel) before the producer rewrites them for the tile kPanelSlots
// later: lane 0 of each WG0 warp after its warp's last tile-info read, or, for a tile of the CTA's
// static item (read from the plan, softmax_loop), after the tile's s_full wait (4), the issuer
// after its tile-info reads (layer: lane 0 of warp 11 behind the warp barrier that follows every
// lane's reads, issuer_loop_warp) (1), the issuer's tcgen05.commit after the tile's QK (1) and the
// tcgen05.commits of WG1 warps 6 and 7 after the tile's PV halves (2): the tile info's generic
// readers and the panel's two MMAs each release the slot themselves (no reliance on one commit
// covering another thread's reads or MMAs).
constexpr uint32_t kPanelEmptyLayerArrivals = 4u + 1u + 1u + 2u; // 2: one per PV half
// s_full[b] of the layer's live-column path: the issuer's tcgen05.commit after QK(j) (1) and lane 0
// of each WG1 warp once WG1 has read out buffer b of tile j - kNB (4; for j < kNB its one arrival
// at the start of merge_loop_live): WG0's one wait on s_full(j) then also orders WG1's reads of the
// buffer before WG0's writes of tile j.
constexpr uint32_t kSFullLayerArrivals = 1u + 4u;
// The CTA's static item's Q^T by WG0 + WG1 (item_q8_poll: 256 threads poll the item's Q8 records
// while the producer group gathers the item's tiles), signaled on q_full[1] (unused otherwise: the
// layer has one Q^T buffer, kNQ = 1) with one arrival per thread; the producer marks the item's
// tiles' qb with kQByWg1 for the issuer
constexpr int kBQFullWg1 = kBQFull + 1;
constexpr uint32_t kQFullWg1Arrivals = 256u; // WG0 + WG1 (item_q8_poll)
constexpr int kQByWg1 = 0x100;
__host__ __device__ constexpr uint32_t item_bar_count(int i) {
  return i < kBPanelEmpty ? uint32_t(kProdThreads / 32) // panel_full (one per producer warp)
         : i < kBQFull    ? kPanelEmptyLayerArrivals    // panel_empty (layer live-column path)
         : i < kBQEmpty
             ? (i == kBQFullWg1 ? kQFullWg1Arrivals
                                : uint32_t(kProdThreads)) // q_full (q_full[1]: WG0 + WG1)
         : i < kBSFull    ? 1u                            // q_empty
         : i < kBSFree    ? kSFullLayerArrivals           // s_full (layer live-column path)
         : i < kBPFull    ? 4u                            // s_free
         : i < kBOFull    ? 4u                            // p_full
         : i < kBOFree    ? 2u  // o_full (the PV's two halves, WG1 warps 6, 7)
         : i < kBLFull    ? 4u  // o_free
         : i < kBCoefFull ? 4u  // l_full (layer live-column path)
                          : 1u; // coef_full (layer live-column path)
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
  // the whole-range kernel's merge_step: a = 1 if M = Mn, else ex2.approx.ftz.f32(RN(M - Mn)); b =
  // 1 if lse = Mn, else ex2.approx.ftz.f32(RN(lse - Mn)); Mn is M or lse, so one exponential
  // (tc_exp2) of the other one's difference serves both
  const bool keep = M == Mn;
  const float ex = tc_exp2(__fsub_rn(keep ? lse : M, Mn));
  const float a = keep ? 1.f : ex;
  const float b = lse == Mn ? 1.f : ex;
  W = __fadd_rn(__fmul_rn(W, a), b);
  M = Mn;
  return MergeCoef{a, b};
}
// The item's record values and lse and the token's merged values in the whole-range kernel's form
// (attn/ merged_value / merged_lse): acc / W by div.rn (__fdiv_rn, IEEE division; 0 for W = 0, a
// dead column) and lse = RN(M + log2f(W)) (-inf for W = 0).
__device__ __forceinline__ float merged_lse(float M, float W) {
  return W > 0.f ? __fadd_rn(M, log2f(W)) : -INFINITY;
}
__device__ __forceinline__ float merged_value(float acc, float W) {
  return W > 0.f ? __fdiv_rn(acc, W) : 0.f;
}

// Column = head; a column is valid for the token's heads.
template <class C> __device__ __forceinline__ bool col_valid(int col, int heads) {
  return col < heads;
}

// The kPvIn slots pvin_off(tok, s, h) of a head's arena (main heads in the main arena, tail heads
// h - 16 in the tail arena) hold the head's segment records; the other instances of the slot write
// their own formats into the same slots (rec_tag, ia_m3_sync.cuh, lists them).
constexpr int kLayerMainHeads = 16;
static_assert(kLayerMainHeads == kMaxHeads,
              "the main heads' records in the main arena, the tail heads' in the tail arena");
// Segment record g of (token, head) as self-validating 16-B records, e the call's slot epoch (the
// main arena's; the slot's tail arena advances with it, one per call):
//   - value record r: {BF16 pair 2r, BF16 pair 2r+1, e, rec_tag(e)} at
//     pvin_off(tok, g, h) + 16 r;
//   - the lse record: {FP32 lse, e, kSegLseMagic, rec_tag(e)} at pvin_off(tok, kSegLseSlot0 + g, h)
//     (seg_lse_at).
// Each record is one single-copy 16-B store (st_rec_gpu), written for the segments g > 0 and for
// empty segments (segment 0's non-empty result stays in its merger's stash). The token's merger
// polls every record it reads until its words 2 and 3 are the call's (seg_rec_hi, seg_lse_hi) and
// the lse record's epoch word is e (ld_rec_gpu): no release by the writer, no acquire by the
// reader. rec_tag (ia_m3_sync.cuh) states why no word of another format equals rec_tag(e) and a
// record of an earlier call carries another epoch. kSegLseMagic marks the lse record format: a
// positive signaling NaN, none of the other formats' magics. G = item_segments(N) = 2 at every N of
// the instance, so the value records fill slots 0 .. 1 and the lse records slots 4 .. 5 of the
// token's first kSegSlots slots.
constexpr int kMergeGMax = ::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMin);
constexpr int kSegRecs = kVDim / 4;                  // four BF16 dimensions per record
constexpr int kSegSlotRecs = arena::kAttnRecPerHead; // records per kPvIn slot (48)
constexpr int kSegLseSlot0 = 2 * kMergeGMax;         // the lse record of segment g: slot 4 + g
constexpr uint32_t kSegLseMagic = 0x7FB15E5Eu;
static_assert(kMergeGMax == 2 &&
                  ::m3ia::tp7m_policy::item_segments(::m3ia::tp7m_policy::kNMax) == kMergeGMax,
              "G = 2 at every N of the instance (item_segments is non-increasing in N)");
static_assert(kSegRecs == kSegSlotRecs && kSegRecs == 48, "one slot holds the BF16 values");
static_assert(kSegLseSlot0 == 4 && kSegLseSlot0 + kMergeGMax == 6 && 2 * arena::kSegSlots == 16 &&
                  kSegLseSlot0 + kMergeGMax <= 2 * arena::kSegSlots &&
                  2 * arena::kSegSlots <= arena::kMaxGlobalSplits,
              "slots 0 and 1 hold the values and slots 4 and 5 hold the LSE");
static_assert((kSegLseMagic & 0xFF800000u) == 0x7F800000u && (kSegLseMagic & 0x00400000u) == 0u &&
                  (kSegLseMagic & 0x003FFFFFu) != 0u && kSegLseMagic != 0x7FA5C3E1u &&
                  (kSegLseMagic & 0xFFFFFE00u) != 0x7FA5D200u,
              "kSegLseMagic: a positive signaling NaN, neither attn_b9_16's flag magic 0x7FA5C3E1 "
              "nor one of its check words 0x7FA5D200 .. 0x7FA5D3FF");
// Words 2 and 3 of a value record and of an lse record of epoch e, as one 64-bit compare.
__device__ __forceinline__ uint64_t seg_rec_hi(uint32_t e) {
  return uint64_t(e) | (uint64_t(rec_tag(e)) << 32);
}
__device__ __forceinline__ uint64_t seg_lse_hi(uint32_t e) {
  return uint64_t(kSegLseMagic) | (uint64_t(rec_tag(e)) << 32);
}
// Value record r of (token unit, segment g, head col).
__device__ __forceinline__ uint8_t *seg_rec_at(uint8_t *pv_main, uint8_t *pv_tail, int unit, int g,
                                               int col, int r) {
  return (col < kLayerMainHeads ? pv_main + arena::pvin_off(unit, g, col)
                                : pv_tail + arena::pvin_off(unit, g, col - kLayerMainHeads)) +
         16 * r;
}
// The lse record of (token unit, segment g, head col): + 0 of slot kSegLseSlot0 + g.
__device__ __forceinline__ uint8_t *seg_lse_at(uint8_t *pv_main, uint8_t *pv_tail, int unit, int g,
                                               int col) {
  const int slot = kSegLseSlot0 + g;
  return col < kLayerMainHeads ? pv_main + arena::pvin_off(unit, slot, col)
                               : pv_tail + arena::pvin_off(unit, slot, col - kLayerMainHeads);
}
// The call's slot epoch as the merger reads it: the CTA's own main-arena epoch word, which the
// entry's slot advance stored (thread 0, ordered before every later read of the CTA by the entry's
// CTA barrier); every CTA's word holds the call's epoch (each advances its own word once per call).
__device__ __forceinline__ uint32_t seg_rec_epoch(const uint8_t *pv_main) {
  return ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(pv_main + arena::kEpochAttn) +
                        blockIdx.x);
}
// The merging item's own segment (layer, the token's segment 0): WG1 stashes its BF16 record values
// in panel slot 4, the first op-scratch panel (C::kXPanelOff; free at the item's end: every MMA of
// the item completed, QK(last) before s_full and PV(last) before o_full, both waited before the
// stash, the producer's copies landed before their panel_full and no tile follows, every item being
// static): BF16 [20 columns][192 dims], then the 20 FP32 lse, then the segment index (int); the
// merge reads its own segment there. A segment g > 0 stages its records at the same place.
// kItemDyn: the dynamic shared memory base, which is the op scratch base of the layer item
// (ia_tp7m_item_phase.cuh passes the context's smem = dyn).
constexpr uint32_t kSegStashLseOff = 20u * uint32_t(kVDim) * 2u;
constexpr uint32_t kSegStashGOff = kSegStashLseOff + 20u * 4u;
constexpr uint32_t kSegStashBytes = kSegStashGOff + 4u;
static_assert(kSegStashBytes <= kPanelBytes, "the BF16 stash fits one op-scratch panel");
extern __shared__ __align__(1024) uint8_t kItemDyn[];
__device__ __forceinline__ void sts_f32(uint32_t a, float v) {
  asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory");
}
// The token's segment merge (merge_segments_layer_body below): kMergeTasks tasks of 16 dims
// (merge_segments_tasks) on a group of kThreads threads (named barrier bar); per dim the merge
// arithmetic in segment order; the output is the token's O image (slots past the rank's heads:
// zero codes, scale byte 127), then the group's barrier and one release arrival on kCntOImage.
constexpr int kMergeTasks = ::m3ia::tp7m::region::kOImgHeads * 12;
static_assert(::m3ia::tp7m::region::kOImgHeads == 20 && kVDim == 12 * 16,
              "20 head slots of 12 sixteen-dim tasks");
// Packed FP32 pairs of the token's segment merge (sm_100): (a0, a1) = (fma(b, o0, a0 c),
// fma(b, o1, a1 c)) and (d0, d1) = (a0 r, a1 r), each element the scalar IEEE operations (no .ftz),
// so bitwise the scalar forms.
__device__ __forceinline__ void seg_merge_pair(float &a0, float &a1, float c, float b, float o0,
                                               float o1) {
  uint64_t A, Cc, Bb, O, T;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %1};" : "=l"(Cc) : "f"(c));
  asm("mov.b64 %0, {%1, %1};" : "=l"(Bb) : "f"(b));
  asm("mov.b64 %0, {%1, %2};" : "=l"(O) : "f"(o0), "f"(o1));
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(T) : "l"(A), "l"(Cc));
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(A) : "l"(Bb), "l"(O), "l"(T));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a0), "=f"(a1) : "l"(A));
}
__device__ __forceinline__ void seg_scale_pair(float a0, float a1, float r, float &d0, float &d1) {
  uint64_t A, R, D;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %1};" : "=l"(R) : "f"(r));
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(R));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(d0), "=f"(d1) : "l"(D));
}
// Thread task u = gt + kThreads t (u < 20 x 12) = head slot u / 12, dims 16 (u % 12) .. + 15: one
// 16-B chunk of the token's O image row (the slot's K position 192 h + 16 l16 is a multiple of 16,
// so the token swizzle keeps the chunk whole); a K32 group is the two tasks 2 p, 2 p + 1 of one
// slot (12 tasks per slot: an even count), which sit in the lanes 2 p', 2 p' + 1 of one warp
// (kThreads is a multiple of 32), so the group's amax is one xor-1 shuffle. One round of 240 tasks
// on 256 threads; each task's arithmetic as packed FP32 pairs (seg_merge_pair / seg_scale_pair,
// bitwise the scalar operations), so the O image bytes are those of the scalar form.
// One task at a time (the task loop is not unrolled, so a task's G x 5 records, 4 value records
// and the lse record per segment, are the only record registers live, also for the producer
// group's 96 threads with three tasks each): the task's record loads are issued together, then
// rounds re-load every record whose epoch and tag words are not yet the call's (all of a round's
// loads in flight together; the writers made no release). The polls are unbounded: each polled
// record is one of segment g != g_own of this token, whose item is static
// (tp7m_policy::static_items_fit: it runs in every call, on its own CTA from ITEM's start) and
// writes all its records of every valid head in this call (merge_loop_live, or seg_records_empty
// for an empty segment, also segment 0's on this group's own CTA before this merge). kThreads
// 256 (WG0 + WG1 of the merging item): its own segment from its stash instead of records. The
// segments' merge coefficients first (merge_step in segment order), then the values per quarter
// chunk of 4 dims, so that 4 accumulators and 4 stash values are live at a time: per value the
// chain acc = fma(b, o, RN(acc a)) over the segments in segment order, then div.rn(acc, W) and the
// bf16 rounding.
// The task loop of the token's segment merge (merge_segments_layer_body). kFixed: the static item's
// merger (WG0 + WG1, kThreads 256), G = 2 segments with its own segment 0 in the stash (g_own = 0),
// both known at compile time, so that the code holds only the records of segment 1 and the stash
// values of segment 0. The general form (kFixed false: G = a.G, g_own = -1) is the producer group's
// merge (kThreads 96), every segment from its records. The merge runs once per token and call, so
// its code is fetched cold into the SM's instruction cache: the compile-time form keeps the
// merger's path short.
template <class C, int kThreads, bool kFixed>
__device__ __forceinline__ void merge_segments_tasks(const ItemArgs &a, int unit, int gt,
                                                     uint32_t epoch, uint32_t st) {
  constexpr int kT = (kMergeTasks + kThreads - 1) / kThreads;
  const int G = kFixed ? 2 : a.G;
  const int g_own = kFixed ? 0 : -1; // the segment held in the group's stash (-1: none)
#pragma unroll 1
  for (int t = 0; t < kT; ++t) {
    if (gt - (gt & 31) + kThreads * t >= kMergeTasks)
      break; // warp-uniform: no task of this warp in step t
    const int u = gt + kThreads * t, col = u / 12, l16 = u - col * 12;
    const bool in = u < kMergeTasks, live = in && col_valid<C>(col, a.heads);
    // the task's O-image code address formed before the record polls, pinned by an empty volatile
    // asm
    uint8_t *code = a.pv_main + ::m3ia::tp7m::region::oimg_code_off(unit, col, 16 * l16);
    asm volatile("" : "+l"(code));
    uint8_t *const sf = a.pv_main + ::m3ia::tp7m::region::oimg_sf_off(unit, col, 16 * l16);
    // value records 4 l16 .. 4 l16 + 3 of each segment (dims 16 l16 .. + 15), all in one kPvIn
    // slot, and the segment's lse record, in one round trip
    uint64_t rlo[kMergeGMax][4], rhi[kMergeGMax][4], llo[kMergeGMax], lhi[kMergeGMax];
#pragma unroll
    for (int g = 0; g < kMergeGMax; ++g) {
      llo[g] = 0u;
      lhi[g] = 0u;
      if (live && g < G && g != g_own)
        ld_rec_gpu(seg_lse_at(a.pv_main, a.pv_tail, unit, g, col), llo[g], lhi[g]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        rlo[g][k] = 0u;
        rhi[g][k] = 0u;
        if (live && g < G && g != g_own)
          ld_rec_gpu(seg_rec_at(a.pv_main, a.pv_tail, unit, g, col, 4 * l16) + 16 * k, rlo[g][k],
                     rhi[g][k]);
      }
    }
    // the own segment's lse from the stash (its values are read per quarter chunk below)
    float slse = -INFINITY;
    if (live && g_own >= 0)
      slse = lds_f32(st + kSegStashLseOff + 4u * uint32_t(col));
    // the segments' merge coefficients (a, b) in segment order; the compile-time form (own segment
    // 0 first in the merge order) takes the stash's merge step before the record polls (the same
    // operations on the same values in the same order, so the O image is bitwise the same)
    float M = -INFINITY, W = 0.f;
    MergeCoef mcs[kMergeGMax];
#pragma unroll
    for (int g = 0; g < kMergeGMax; ++g)
      mcs[g] = MergeCoef{1.f, 0.f};
    if (kFixed && live)
      mcs[0] = merge_step(M, W, slse);
    // a record is used only when both its epoch word and its tag word are the call's (and the lse
    // record's word 2 is kSegLseMagic)
    const uint64_t want = seg_rec_hi(epoch), lse_want = seg_lse_hi(epoch);
#pragma unroll 1
    for (bool stale = true; stale;) { // one L2 round trip per round, no back-off sleep
      stale = false;
#pragma unroll
      for (int g = 0; g < kMergeGMax; ++g) {
        if (!(live && g < G && g != g_own))
          continue;
        if (uint32_t(llo[g] >> 32) != epoch || lhi[g] != lse_want) {
          stale = true;
          ld_rec_gpu(seg_lse_at(a.pv_main, a.pv_tail, unit, g, col), llo[g], lhi[g]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (rhi[g][k] != want) {
            stale = true;
            ld_rec_gpu(seg_rec_at(a.pv_main, a.pv_tail, unit, g, col, 4 * l16) + 16 * k, rlo[g][k],
                       rhi[g][k]);
          }
      }
    }
    // the task's 16 bf16 results as pairs (word k: dims 2 k, 2 k + 1, the lower dim low)
    uint32_t vw[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      vw[k] = 0u;
    uint32_t amax = 0u;
    if (live) {
#pragma unroll
      for (int g = 0; g < kMergeGMax; ++g) {
        if (g >= G)
          break;
        if (kFixed && g == 0)
          continue; // its step precedes the record polls (above)
        mcs[g] = merge_step(M, W, g == g_own ? slse : __uint_as_float(uint32_t(llo[g])));
      }
      // per quarter chunk qc (dims 16 l16 + 4 qc .. + 3): acc = fma(b, o, acc a) over the segments
      // in segment order (a segment with b = 0 skipped), value pairs packed (bitwise the scalar
      // form); then acc / W per value (merged_value: div.rn), rounded to bf16 by one
      // cvt.rn.bf16x2.f32 per pair (each element the same RN rounding as f32_to_bf16_bits), and the
      // amax of the 16 bf16 magnitudes as halfword maxima of the packed pairs (an unsigned maximum
      // of the same 16 values): bitwise the scalar forms. The merge runs once per token, fetched
      // cold into the instruction cache, so the four quarters are one rolled loop (code size
      // matters more than issue rate here). Each quarter consumes one record and produces two BF16
      // pairs.
      uint32_t mm = 0u;
#pragma unroll 1
      for (int qc = 0; qc < 4; ++qc) {
        uint2 stash = make_uint2(0u, 0u);
        if (g_own >= 0)
          stash = lds_64(st + uint32_t(col * kVDim + 16 * l16 + 4 * qc) * 2u);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < kMergeGMax; ++g) {
          if (g >= G)
            break;
          const MergeCoef mc = mcs[g];
          if (mc.b == 0.f)
            continue;
          const bool own = g == g_own;
#pragma unroll
          for (int k = 0; k < 4; k += 2) {
            const uint64_t rv = rlo[g][0];
            const uint32_t pair =
                own ? (k == 0 ? stash.x : stash.y) : (k == 0 ? uint32_t(rv) : uint32_t(rv >> 32));
            const float o0 = bf16_bits_to_f32(uint16_t(pair));
            const float o1 = bf16_bits_to_f32(uint16_t(pair >> 16));
            seg_merge_pair(acc[k], acc[k + 1], mc.a, mc.b, o0, o1);
          }
        }
        // the next quarter's record into rlo[g][0]; the earlier rounds' words down by two,
        // this round's into vw[6], vw[7]
#pragma unroll
        for (int g = 0; g < kMergeGMax; ++g)
#pragma unroll
          for (int k = 0; k < 3; ++k)
            rlo[g][k] = rlo[g][k + 1];
#pragma unroll
        for (int k = 0; k < 6; ++k)
          vw[k] = vw[k + 2];
#pragma unroll
        for (int k = 0; k < 4; k += 2) {
          const uint32_t w = pack_bf16x2(merged_value(acc[k], W), merged_value(acc[k + 1], W));
          vw[6 + (k >> 1)] = w;
          mm = __vmaxu2(mm, w & 0x7fff7fffu);
        }
      }
      amax = (mm & 0xffffu) > (mm >> 16) ? (mm & 0xffffu) : (mm >> 16);
    }
    {
      const uint32_t other = __shfl_xor_sync(0xffffffffu, amax, 1);
      amax = amax > other ? amax : other;
    }
    if (!in)
      continue;
    // one store sequence for both cases (a head slot the rank does not have: zero codes, scale byte
    // 127), and the group's scale byte stored by both of its tasks (l16 even and odd: the same e
    // after the amax exchange above, the same byte to the same address), so no branch or lane test:
    // the same bytes
    const int e = live ? mx_exponent_bf16_value(__uint_as_float(amax << 16)) : 0;
    uint32_t cw[4] = {0u, 0u, 0u, 0u};
    if (live) {
      const float mul = mx_scale_mul(e);
      const uint32_t pm = qmx_payload_mask(e) & 0xffu;
      // the codes of value pairs: (y0 2^-e, y1 2^-e) as one mul.rn.f32x2, then one e4m3x2
      // conversion (each byte the code of its value alone), each byte masked by the payload mask
      const uint32_t pm2 = pm | (pm << 8);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float c0, c1, c2, c3;
        seg_scale_pair(bf16_bits_to_f32(uint16_t(vw[2 * q])),
                       bf16_bits_to_f32(uint16_t(vw[2 * q] >> 16)), mul, c0, c1);
        seg_scale_pair(bf16_bits_to_f32(uint16_t(vw[2 * q + 1])),
                       bf16_bits_to_f32(uint16_t(vw[2 * q + 1] >> 16)), mul, c2, c3);
        cw[q] = (e4m3x2_from_f32(c0, c1) & pm2) | ((e4m3x2_from_f32(c2, c3) & pm2) << 16);
      }
    }
    *reinterpret_cast<uint4 *>(code) = make_uint4(cw[0], cw[1], cw[2], cw[3]);
    *sf = uint8_t(mx_scale_byte(e));
  }
}
template <class C, int kThreads>
__device__ __forceinline__ void merge_segments_layer_body(const ItemArgs &a, int unit, int gt,
                                                          int bar) {
  static_assert(kThreads % 32 == 0, "whole warps");
  static_assert(C::kRingPanels == 4 && C::kPanelSlots == 6,
                "the stash's panel slot 4 is the first op-scratch panel");
  static_assert(C::kXPanelOff % 16u == 0, "the stash's 8-B loads are aligned");
  if (a.G > kMergeGMax)
    __trap();
  const uint32_t epoch = seg_rec_epoch(a.pv_main); // in flight with the first task's record loads
  const uint32_t st = smem_u32(kItemDyn + C::kXPanelOff);
  if constexpr (kThreads == 256) {
    int g_own;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(g_own) : "r"(st + kSegStashGOff));
    // WG0 + WG1 of the token's segment-0 item, the merger. Invariant: (g_own, G) = (0, 2) on every
    // call (g_own: the stash's g word, 0, stored in merge_loop_live by the thread that sets fl[2],
    // which gates this call; G = item_segments(N) = 2 at every N of the instance, the
    // static_assert after kMergeGMax), so the 256-thread merge always runs the compile-time form
    // (kFixed), the only form compiled into this out-of-line function. Any other (g_own, G) traps,
    // as G > kMergeGMax does above.
    if (g_own != 0 || a.G != 2)
      __trap();
    merge_segments_tasks<C, kThreads, true>(a, unit, gt, epoch, st);
  } else {
    merge_segments_tasks<C, kThreads, false>(a, unit, gt, epoch, st);
  }
  // every thread of the group stored its part of the token's image and fenced its stores to the
  // async proxy (the OPROJ units copy the image with cp.async.bulk; the writer's own fence before
  // the release)
  fence_proxy_async_global();
  named_sync(bar, kThreads);
  if (gt == 0) // gpu-scope release (red.async.release: cumulative over the group's image stores,
               // the thread not blocked)
    red_async_release_gpu_add(a.oimg_cnt + unit / ::m3ia::tp7m_policy::kOprojGroupTokens, 1u);
}
// The token's segment merge runs once per token (at an item's end): out of line (__noinline__), so
// that the per-tile loops of its callers (softmax, merge and producer roles) keep only the call. It
// takes the five argument fields it reads as scalars (no ItemArgs address escapes, so the callers
// keep their arguments in registers).
template <class C, int kThreads>
__device__ __noinline__ void merge_segments_layer_ool(int G, int heads, uint8_t *pv_main,
                                                      uint8_t *pv_tail, uint32_t *oimg_cnt,
                                                      int unit, int gt, int bar) {
  ItemArgs a{};
  a.G = G;
  a.heads = heads;
  a.pv_main = pv_main;
  a.pv_tail = pv_tail;
  a.oimg_cnt = oimg_cnt;
  merge_segments_layer_body<C, kThreads>(a, unit, gt, bar);
}
template <class C, int kThreads>
__device__ __forceinline__ void merge_segments_layer(const ItemArgs &a, int unit, int gt, int bar) {
  merge_segments_layer_ool<C, kThreads>(a.G, a.heads, a.pv_main, a.pv_tail, a.oimg_cnt, unit, gt,
                                        bar);
}
// The token's segment merge on the producer group (kProdThreads threads, named barrier bar; warp
// gw, lane); WG0 + WG1 call merge_segments_layer<C, 256> directly.
template <class C>
__device__ void merge_segments(const ItemArgs &a, int unit, int gw, int lane, int bar) {
  merge_segments_layer<C, kProdThreads>(a, unit, 32 * gw + lane, bar);
}
// The producer group (96 threads): the records of an empty segment (value records O = 0, lse
// records lse = -inf), out of line.
template <class C>
__device__ __noinline__ void seg_records_empty(uint8_t *pv_main, uint8_t *pv_tail, int unit, int g,
                                               int heads, uint32_t epoch, int pt) {
  const uint32_t tag = rec_tag(epoch);
  for (int r = pt; r < 20 * kSegRecs; r += kProdThreads) {
    const int col = r / kSegRecs;
    if (col_valid<C>(col, heads))
      st_rec_gpu(seg_rec_at(pv_main, pv_tail, unit, g, col, r - col * kSegRecs), 0u, 0u, epoch,
                 tag);
  }
  for (int col = pt; col < 20; col += kProdThreads)
    if (col_valid<C>(col, heads))
      st_rec_gpu(seg_lse_at(pv_main, pv_tail, unit, g, col), __float_as_uint(-INFINITY), epoch,
                 kSegLseMagic, tag);
}

// =====================================================================================================================
// Producer group (warps 8..10, pt = 0..95): claims items, plans their tiles, loads Q^T, gathers the
// panels.
// =====================================================================================================================
struct ProducerState {
  uint32_t tile;  // tiles issued by this CTA
  uint32_t qitem; // Q^T loads issued
};

// The layer K8 injection of a tile (rows past .. past + 7 of the request from the K8 records into
// the panel; called by every producer thread, as signal_tile's injection path): out of line
// (__noinline__), with scalar arguments, so that the per-tile producer loop keeps only the call.
// The K8 record loads go out before the producer barriers, so their L2 round trip overlaps the
// barrier waits.
__device__ __noinline__ void inject_k8_layer(const uint8_t *arena_main, uint32_t epoch,
                                             const int *info_blk, uint32_t panel, int req, int past,
                                             int pt) {
  // the thread's chunks idx = pt + 96 t: the two K8 records of each chunk (dims 16 c16 .. + 15, tag
  // = the slot epoch) of the request's step rows r8 = idx / 16. Their addresses depend on the step
  // alone (not on the tile info), so every load is issued first, before the producer barriers below
  // (their L2 round trip overlaps the barrier waits); the tile's block ids then select the chunks
  // whose row lies in this tile, and only those are polled (re-loaded while stale) and stored. A
  // load of another chunk's record is not used (the records are self-validating; the region holds
  // every token of the request).
  constexpr int kInj = (kTokPerReq * 16 + kProdThreads - 1) / kProdThreads;
  uint64_t lo[kInj][2], hi[kInj][2];
#pragma unroll
  for (int t = 0; t < kInj; ++t) {
    const int idx = pt + kProdThreads * t;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      lo[t][hh] = 0u;
      hi[t][hh] = 0u;
    }
    if (idx < kTokPerReq * 16) {
      const int r8 = idx >> 4, c16 = idx & 15;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ld_rec_gpu(arena_main + arena::k8_rec_off(req * kTokPerReq + r8, 2 * c16 + hh), lo[t][hh],
                   hi[t][hh]);
    }
  }
  named_sync(
      kBarProd,
      kProdThreads); // every thread's copies of the tile completed (zero fill of the step's rows)
  // the tile's block ids into registers, then a producer barrier: every producer thread's read of
  // the slot's tile info precedes any rewrite of it (issue_tile of tile idx + kPanelSlots / the end
  // marker, after panel_empty)
  int tblk[kTileBlocks];
#pragma unroll
  for (int q = 0; q < kTileBlocks; ++q)
    tblk[q] = info_blk[q];
  named_sync(kBarProd, kProdThreads);
#pragma unroll
  for (int t = 0; t < kInj; ++t) {
    const int idx = pt + kProdThreads * t;
    if (idx < kTokPerReq * 16) {
      const int r8 = idx >> 4, c16 = idx & 15, pos = past + r8, blk = pos >> 4;
      int e = -1;
#pragma unroll
      for (int q = 0; q < kTileBlocks; ++q)
        if (tblk[q] == blk)
          e = q;
      if (e >= 0) {
        const uint32_t dst = panel + panel_off(e * kBlockRows + (pos & 15), c16);
        const int tok = req * kTokPerReq + r8;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          while (uint32_t(hi[t][hh] >> 32) != epoch)
            ld_rec_gpu(arena_main + arena::k8_rec_off(tok, 2 * c16 + hh), lo[t][hh], hi[t][hh]);
          sts_64(dst + 8u * uint32_t(hh),
                 make_uint2(uint32_t(lo[t][hh]), uint32_t(lo[t][hh] >> 32)));
        }
      }
    }
  }
}
// The selection of token tok (request req) into the plan (block ids and block row addresses
// of the token's tiles, padded to whole tiles with -1 / zero16); returns the entry count. Every
// producer thread; ends with a producer barrier.
template <class C>
__device__ int plan_selection(const ItemArgs &a, const Smem<C> &sm, int tok, int req, int pt) {
  static_assert(
      arena::kSelRecPerTok <= kProdThreads && 6 * (arena::kSelRecPerTok - 1) >= kSelMax &&
          arena::kSelRecSlots == 6,
      "one selection record per producer thread; the entry records cover the 128 entries");
  int *fl = sm.plan_fl(), *eb = sm.ent_blk();
  const uint8_t **ea = sm.ent_addr();
  if (pt < arena::kSelRecPerTok) {
    const uint8_t *p = a.arena_main + arena::selrec_off(tok, pt);
    uint64_t lo, hi;
    ld_rec(p, lo, hi);
    while (uint32_t(hi >> 32) != a.epoch) // one L2 round trip per poll, no back-off sleep
      ld_rec(p, lo, hi);
    const uint32_t w[3] = {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi)};
    if (pt == 0) {
      fl[1] = int(w[0]);
      fl[2] = int(w[1]);
      fl[3] = int(w[2]);
      fl[0] = 0; // the plan's K8-injection tiles (bits ORed below, after the producer barrier)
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
  const uint32_t w0 = uint32_t(fl[1]), w1 = uint32_t(fl[2]);
  const int count = min(arena::sel_count(uint32_t(fl[3])), kSelMax);
  const int padded = (count + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
  // the thread's entries e = pt + 96 i: block ids first, then every block-table load, then the
  // addresses (the request's block-table row read once)
  constexpr int kPer = (kSelMax + kProdThreads - 1) / kProdThreads;
  int blks[kPer], pages[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = pt + kProdThreads * i;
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
    blks[i] = blk;
  }
  const int row = a.req_id != nullptr ? a.req_id[req] : req;
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    pages[i] = blks[i] >= 0 ? a.btab[size_t(row) * a.bt_pitch + (blks[i] >> 5)] : 0;
  const int past_req = a.past[req];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int e = pt + kProdThreads * i;
    if (e < padded) {
      const int blk = blks[i];
      eb[e] = blk;
      ea[e] = blk >= 0 ? a.kpool + (size_t(pages[i]) * 32 + size_t(blk & 31)) * kBlockRows * kKDim
                       : a.zero16;
      // tile e / 8 holds a step row past the history (the gather's K8 injection after its copies
      // landed)
      if (blk >= 0 && blk * kBlockRows + kBlockRows > past_req &&
          blk * kBlockRows <= past_req + kTokPerReq - 1)
        atomicOr(reinterpret_cast<unsigned *>(fl + 0), 1u << (e / kTileBlocks));
    }
  }
  named_sync(kBarProd, kProdThreads);
  return count;
}

// The layer gather's destinations: row 16 e + 2 i + hh (block e, row parity hh), 16-B column c16 at
// the task base region (c16 >> 2) + (16 e + hh) x 64, + (((c16 & 3) << 4) ^ ((i & 3) << 4)) + 128
// i: panel_off's.
__host__ __device__ constexpr bool gather_offsets_match() {
  for (int c16 = 0; c16 < 16; ++c16)
    for (int e = 0; e < kTileBlocks; ++e)
      for (int hh = 0; hh < 2; ++hh)
        for (int i = 0; i < 8; ++i)
          if (uint32_t(c16 >> 2) * kRegionBytes + uint32_t(kBlockRows * e + hh) * 64u +
                  ((uint32_t(c16 & 3) << 4) ^ (uint32_t(i & 3) << 4)) + uint32_t(i) * 128u !=
              panel_off(kBlockRows * e + 2 * i + hh, c16))
            return false;
  return true;
}
static_assert(gather_offsets_match(),
              "the gather tasks' immediate destinations are the panel layout's");
// cp.async of 16 B at immediate offsets from a destination and a source base with the row's
// liveness as cp.async's ignore-src predicate (PTX 7.5): the row 2 i + hh of the task (kRow2 = 2 i)
// is live when kRow2 < lim; otherwise the 16 B are zero-filled without reading the source. The
// compare lives in the asm, so the predicate feeds the copy directly (no src-size register select
// per copy). No L2::256B prefetch-size hint: a warp's copies already request both 128-B lines of
// each 256-B K row (its 512 contiguous source bytes), so the hint would only add prefetch requests
// for lines the same instruction reads.
template <int kDst, int kSrc, int kRow2>
__device__ __forceinline__ void cp_async_16_rowlim_at(uint32_t dst_smem, const void *src, int lim) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.le.s32 p, %2, %5;\n\tcp.async.cg.shared.global [%0+%3], "
               "[%1+%4], 16, p;\n\t}" ::"r"(dst_smem),
               "l"(src), "r"(lim), "n"(kDst), "n"(kSrc), "n"(kRow2)
               : "memory");
}
// The cp.async copies of tile ti of the planned item into panel `panel` (the plan: block ids and
// row addresses in the op scratch): task tau = 32 e + 2 c16 + hh = block e, 16-B column c16, rows 8
// hh .. 8 hh + 7, at immediate offsets from the task's bases (R0 = 16 e + 8 hh is a multiple of 8,
// so the 64-B swizzle of row R0 + i is i >> 1); rows beyond the block's history zero-filled without
// reading their source (the step's rows are injected later). The same 2,048 copies (destinations,
// zero fills, the bytes of every live row) as one per chunk.
template <class C>
__device__ __forceinline__ void gather_planned_tile(const ItemArgs &, const Smem<C> &sm,
                                                    uint32_t panel, int ti, int past, int pt) {
  // task tau = 32 e + 2 c16 + hh: block e, 16-B column c16, the block's rows of parity hh (rows 2 i
  // + hh, i < 8). Copy i of a warp writes rows 2 i (lanes hh = 0) and 2 i + 1 (hh = 1) of its
  // block: 64 B per column region and row, the two rows in the two 64-B halves of the 128-B bank
  // window (row R at R x 64), so a warp's 512 B take 4 shared memory wavefronts (rows of one
  // parity, 8 hh + i, would take 8); the sources are the block's adjacent rows 2 i, 2 i + 1 (512
  // contiguous bytes). Row R = 16 e + 2 i + hh: swizzle (R >> 1) & 3 = i & 3, offset R x 64 = (16 e
  // + hh) x 64 + 128 i. kProdThreads is a multiple of 32, so tau & 31 (c16, hh) is the thread's own
  // for every task: the per-thread part of the source and destination offsets is formed once, the
  // loop walks the thread's blocks e = pt / 32 + 3 k (the same tasks, copies, sources and
  // destinations as tau = pt + kProdThreads k)
  static_assert(kProdThreads % 32 == 0, "every task of a thread has the same c16 and hh");
  const int c16 = (pt >> 1) & 15, hh = pt & 1;
  const uint32_t sw = uint32_t(c16 & 3) << 4;
  const uint32_t dbt = panel + uint32_t(c16 >> 2) * kRegionBytes + uint32_t(hh) * 64u;
  const int soff = hh * kKDim + 16 * c16;
  const int *eblk = sm.ent_blk() + ti * kTileBlocks;
  const uint8_t *const *eaddr = sm.ent_addr() + ti * kTileBlocks;
#pragma unroll 1
  for (int e = pt >> 5; e < kTileBlocks; e += kProdThreads / 32) {
    const int blk = eblk[e];
    const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
    const int lim = hist - hh; // row 2 i + hh is live when 2 i < lim
    const uint8_t *src = eaddr[e] + soff;
    const uint32_t db = dbt + uint32_t(kBlockRows * e) * 64u;
    const uint32_t d0 = db + sw, d1 = db + (sw ^ 16u), d2 = db + (sw ^ 32u), d3 = db + (sw ^ 48u);
    // the liveness compare 2 i < lim as each copy's ignore-src predicate (cp_async_16_rowlim_at)
    cp_async_16_rowlim_at<0, 0, 0>(d0, src, lim);
    cp_async_16_rowlim_at<128, 2 * kKDim, 2>(d1, src, lim);
    cp_async_16_rowlim_at<256, 4 * kKDim, 4>(d2, src, lim);
    cp_async_16_rowlim_at<384, 6 * kKDim, 6>(d3, src, lim);
    cp_async_16_rowlim_at<512, 8 * kKDim, 8>(d0, src, lim);
    cp_async_16_rowlim_at<640, 10 * kKDim, 10>(d1, src, lim);
    cp_async_16_rowlim_at<768, 12 * kKDim, 12>(d2, src, lim);
    cp_async_16_rowlim_at<896, 14 * kKDim, 14>(d3, src, lim);
  }
}
// The cp.async gather keeps one tile unsignaled (kItemGatherDepth = 2: two tiles' copies in flight
// per producer thread), in registers. signal_tile, once every producer thread waited for its own
// copies of the tile: the K8 rows injected when the tile holds any, the generic writes fenced to
// the async proxy, one panel_full arrival per producer warp.
struct PendingTile {
  int slot, inject, req, past, valid;
};
template <class C>
__device__ __forceinline__ void signal_tile(const ItemArgs &a, const Smem<C> &sm,
                                            const PendingTile &g, int pt) {
  // the K8 injection out of line (once or twice per item; keeps the per-tile producer loop compact)
  if (g.inject)
    inject_k8_layer(a.arena_main, a.epoch, sm.info(g.slot)->blk, sm.panel_s(g.slot), g.req, g.past,
                    pt);
  fence_proxy_async_smem();
  // panel_full: one arrival per producer warp (no Q^T copy is pending: the producer stores the Q^T
  // rows from their records)
  __syncwarp();
  if ((pt & 31) == 0)
    mbar_arrive(sm.bar(kBPanelFull + g.slot));
}
template <class C>
__device__ __forceinline__ void push_tile(const ItemArgs &a, const Smem<C> &sm, PendingTile &lp,
                                          const PendingTile &g, int pt) {
  if (lp.valid) {
    cp_async_wait_1(); // the older tile landed (this thread's copies), the newer one stays in
                       // flight
    signal_tile(a, sm, lp, pt);
  }
  lp = g;
}
template <class C>
__device__ __forceinline__ void flush_tile(const ItemArgs &a, const Smem<C> &sm, PendingTile &lp,
                                           int pt) {
  if (!lp.valid)
    return;
  cp_async_wait_0();
  signal_tile(a, sm, lp, pt);
  lp.valid = 0;
}

template <class C>
__device__ void producer_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int grid, int pt) {
  ProducerState ps{};
  int *fl = sm.flags();
  // One tile kept unsignaled after its commit (tile j is signaled once tile j + 1 is committed:
  // push_tile / flush_tile). Committing tile t waits for the PV of tile t - S (S panel slots); the
  // issuer needs tile j signaled before PV(j), so one unsignaled tile (at most S - 1) excludes the
  // cycle.
  static_assert(::m3ia::tp7m_policy::kItemGatherDepth == 2 && C::kPanelSlots >= 2,
                "one unsignaled tile in registers, fewer than the panel slots");
  const int n_items = a.n_tokens * a.G;
  const uint32_t inc = uint32_t(max(n_items, grid));
  const uint32_t base = (a.use - 1u) * inc;
  // static items (tp7m_policy::static_item_of_cta; numerics-neutral): item k on CTA grid - 1 -
  // item_shift(N) - item_offset(G, k), the shift moving the items below the PROJ tail CTAs as far
  // as 40 item-free CTAs stay below the items (ia_tp7m_policy.h)
  int k = ::m3ia::tp7m_policy::static_item_of_cta(a.n_tokens, cta);
  bool planned = k >= 0; // the static item's plan (phase_item_preplan)
  bool first_static = planned;
  PendingTile lp{0, 0, 0, 0, 0};
  for (;;) {
    if (k < 0) { // claim: every CTA fails exactly once
      if (pt == 0) {
        const uint32_t old = atomicAdd(a.ticket, 1u);
        fl[0] = int(uint32_t(grid) + (old - base));
      }
      named_sync(kBarProd, kProdThreads);
      k = fl[0];
      named_sync(kBarProd, kProdThreads);
      if (k >= n_items) {
        // Selection ACK: made after ITEM by the CTA's consumer thread kLateReleaseTid at
        // its OPROJ start (ia_tp7m_oproj_phase.cuh selection_ack_arrive), behind the CTA barrier
        // that follows this loop, so that its fences do not hold the producer's end marker (and
        // with it every ITEM role's exit) on any item CTA
        break;
      }
    }
    const int unit = k / a.G, g = k - unit * a.G;
    const int req = unit / kTokPerReq, tokj = unit % kTokPerReq;
    const int past = a.past[req];
    flush_tile(a, sm, lp, pt); // before blocking on the plan or a Q^T buffer
    // ---- plan: the segment's tile range ----
    int nsel;
    if (planned) { // the plan's words (plan_fl) and the block ids and addresses of plan_selection,
                   // written before the phase boundary
      nsel = min(arena::sel_count(uint32_t(sm.plan_fl()[3])), kSelMax);
      planned = false;
    } else {
      nsel = plan_selection<C>(a, sm, unit, req, pt);
    }
    const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
    const int t0 = seg_bound(g, ntile_all);
    const int t1 = seg_bound(g + 1, ntile_all);
    // the static item's Q^T is WG0's and WG1's (item_q8_poll), so its tiles' gathers follow at
    // once, with no Q8 record polls
    const bool q_by_wg1 = C::kNQ == 1 && first_static;
    first_static = false;
    // the item's K8-injection tiles (bit ti), from its plan (stable until the next plan's
    // barriers)
    const uint32_t injm = uint32_t(sm.plan_fl()[0]);
    if (t0 >= t1) {
      // empty segment (G > 1 only): the records with O = 0 and lse = -inf
      // (seg_records_empty), the relaxed arrival, and the token's merge when it is segment 0
      seg_records_empty<C>(a.pv_main, a.pv_tail, unit, g, a.heads, a.epoch, pt);
      named_sync(kBarProd, kProdThreads);
      if (pt == 0) { // a relaxed count (the records are tagged); the token's segment 0 merges
        red_relaxed_gpu_add(a.seg_cnt + unit, 1u);
        fl[1] = g == 0;
      }
      named_sync(kBarProd, kProdThreads);
      if (fl[1])
        merge_segments<C>(a, unit, pt >> 5, pt & 31, kBarProd);
      k = -1;
      continue;
    }
    // ---- the item's tiles: tile t0 first, then Q^T, then the rest ----
    const int qb = int(ps.qitem % uint32_t(C::kNQ));
    const auto issue_tile = [&](int ti) {
      const uint32_t j = ps.tile;
      const int slot = int(j % uint32_t(C::kPanelSlots));
      if (j >= uint32_t(C::kPanelSlots))
        mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
      TileInfo *info = sm.info(slot);
      if (pt < kTileBlocks)
        info->blk[pt] = sm.ent_blk()[ti * kTileBlocks + pt];
      if (pt == 0) {
        info->past = past;
        info->tok = tokj;
        info->flags = (ti == t0 ? kFirst : 0) | (ti == t1 - 1 ? kLast : 0);
        info->unit = unit;
        info->g = g;
        info->qb = qb | (q_by_wg1 ? kQByWg1 : 0);
        info->req = req;
      }
      // The tile info written above (threads pt < kTileBlocks: blk; thread 0: the header fields)
      // reaches its readers through the writer's warp's panel_full arrival (one arrival per
      // producer warp, by lane 0 after the warp's __syncwarp, which orders every lane's stores
      // before that arrival; the writers pt < kTileBlocks are lanes of warp 8, whose lane 0
      // arrives): the issuer and WG0 after their panel_full wait (WG0 reads the tile info only for
      // tiles after the CTA's static item, whose tiles it reads from the plan), and the producer's
      // K8 injection (inject_k8_layer / signal_tile: a producer barrier, the block ids copied into
      // registers, a second producer barrier before any producer thread moves on to the slot's
      // rewrite). That rewrite (tile j + kPanelSlots, or the end marker) follows this slot's
      // panel_empty of tile j, whose arrivals include each other reader's release after its last
      // read (kPanelEmptyLayerArrivals: WG0's four warps, the issuer). The cp.async copies read the
      // item's plan, not the tile info, so they need no producer barrier here.
      const bool inject = ((injm >> ti) & 1u) != 0u;
      gather_planned_tile<C>(a, sm, sm.panel_s(slot), ti, past, pt);
      cp_async_commit();
      push_tile(a, sm, lp, PendingTile{slot, int(inject), req, past, 1}, pt);
      ++ps.tile;
    };
    // the item's first tile before its Q^T record polls (below; the static item has none: its Q^T
    // is WG0's and WG1's, so its remaining tiles' gathers follow at once), the rest after them
    issue_tile(t0);
    // ---- Q^T of the item ----
    if (ps.qitem >= uint32_t(C::kNQ))
      mbar_wait(sm.bar(kBQEmpty + qb), ((ps.qitem / uint32_t(C::kNQ)) - 1u) & 1u);
    if (!q_by_wg1) {
      const uint32_t qt = sm.qt_s(qb);
      // one Q8 record (8 dims) per (head, lane), polled for its arena's epoch: every record's
      // first load issued before the first tag check; the buffer is signaled at once (no copy in
      // flight)
      constexpr int kQPer = (kLayerHeadsMax * 32 + kProdThreads - 1) / kProdThreads;
      uint64_t qlo[kQPer], qhi[kQPer];
#pragma unroll
      for (int i = 0; i < kQPer; ++i) {
        const int idx = pt + kProdThreads * i, h = idx >> 5, l = idx & 31;
        qlo[i] = 0u;
        qhi[i] = 0u;
        if (idx < kLayerHeadsMax * 32 && h < a.heads) {
          const bool tl = h >= kLayerMainHeads;
          ld_rec_gpu((tl ? a.arena_tail : a.arena_main) +
                         arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l),
                     qlo[i], qhi[i]);
        }
      }
      // no producer barrier before the stores: QKFIN's setup (phase_item_plan) writes only the
      // Q^T padding rows (h >= heads, rows >= kLayerHeadsMax), the stores below only the valid
      // rows (h < heads), so each byte has one writer
      // tag checks: records i >= 2 (heads >= 6: QKFIN's earlier heads) one by one, then records 0
      // and 1 (heads w and w + 3 of producer warp w, the heads QKFIN finishes last,
      // ia_tp7m_qkfin.cuh kLateHeads) re-polled together, both loads in flight per round (the
      // second does not wait one more round trip after the first)
      static_assert(kQPer == 7 && kProdThreads == 96 && 2 * kProdThreads / 32 <= 6,
                    "records 0 and 1 of a producer thread are main heads 0 .. 5");
#pragma unroll
      for (int i = 2; i < kQPer; ++i) {
        const int idx = pt + kProdThreads * i, h = idx >> 5, l = idx & 31;
        if (idx < kLayerHeadsMax * 32 && h < a.heads) {
          const bool tl = h >= kLayerMainHeads;
          const uint8_t *rec =
              (tl ? a.arena_tail : a.arena_main) +
              arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l);
          const uint32_t tag = tl ? a.tail_epoch : a.epoch;
          while (uint32_t(qhi[i] >> 32) != tag)
            ld_rec_gpu(rec, qlo[i], qhi[i]);
          sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
                 make_uint2(uint32_t(qlo[i]), uint32_t(qlo[i] >> 32)));
        }
      }
      {
        // records 0, 1: main heads (h = pt / 32 and pt / 32 + 3 < kLayerMainHeads <= a.heads),
        // main arena
        const int l = pt & 31, h0 = pt >> 5, h1 = (pt + kProdThreads) >> 5;
        const uint8_t *rec0 = a.arena_main + arena::qag_off(unit, a.head_base + h0, l);
        const uint8_t *rec1 = a.arena_main + arena::qag_off(unit, a.head_base + h1, l);
        bool s0 = uint32_t(qhi[0] >> 32) != a.epoch, s1 = uint32_t(qhi[1] >> 32) != a.epoch;
        while (s0 || s1) { // one L2 round trip per round, no back-off sleep
          if (s0)
            ld_rec_gpu(rec0, qlo[0], qhi[0]);
          if (s1)
            ld_rec_gpu(rec1, qlo[1], qhi[1]);
          s0 = uint32_t(qhi[0] >> 32) != a.epoch;
          s1 = uint32_t(qhi[1] >> 32) != a.epoch;
        }
        sts_64(qt + qt_off(h0, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
               make_uint2(uint32_t(qlo[0]), uint32_t(qlo[0] >> 32)));
        sts_64(qt + qt_off(h1, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
               make_uint2(uint32_t(qlo[1]), uint32_t(qlo[1] >> 32)));
      }
      fence_proxy_async_smem();
      mbar_arrive(sm.bar(kBQFull + qb));
    }
    ++ps.qitem; // the static item's Q^T use of buffer 0 counts too (its q_empty commit, the next
                // item's wait)
    // ---- tiles ----
    for (int ti = t0 + 1; ti < t1; ++ti)
      issue_tile(ti);
    flush_tile(a, sm, lp, pt); // the item's last tile signaled before the next claim
    k = -1;
  }
  flush_tile(a, sm, lp, pt);
  // end marker: one more slot, no gather
  {
    const uint32_t j = ps.tile;
    const int slot = int(j % uint32_t(C::kPanelSlots));
    if (j >= uint32_t(C::kPanelSlots))
      mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
    if (pt == 0)
      sm.info(slot)->flags = kEnd;
    __syncwarp(); // one arrival per producer warp (item_bar_count)
    if ((pt & 31) == 0)
      mbar_arrive(sm.bar(kBPanelFull + slot));
  }
  // Every tcgen05.commit of the phase is observed before ITEM's end invalidates the item barriers
  // (phase_item: CTA barrier, then mbarrier.inval; OPROJ then reuses the op scratch): the
  // panel_empty commit of each slot's last tile (PV(j), one per tile) and the q_empty commit of
  // each Q^T buffer's last item (QK of the item's last tile, one per Q^T load); s_full and o_full
  // are waited for every tile by the softmax and merge warps.
  if (pt == 0) {
    const uint32_t nt = ps.tile;
#pragma unroll 1
    for (uint32_t s = 0; s < uint32_t(C::kPanelSlots); ++s)
      if (nt > s) {
        const uint32_t uses = (nt - s + uint32_t(C::kPanelSlots) - 1u) / uint32_t(C::kPanelSlots);
        mbar_wait(sm.bar(kBPanelEmpty + int(s)), (uses - 1u) & 1u);
      }
#pragma unroll 1
    for (uint32_t q = 0; q < uint32_t(C::kNQ); ++q)
      if (ps.qitem > q) {
        const uint32_t uses = (ps.qitem - q + uint32_t(C::kNQ) - 1u) / uint32_t(C::kNQ);
        mbar_wait(sm.bar(kBQEmpty + int(q)), (uses - 1u) & 1u);
      }
  }
}

// =====================================================================================================================
// WG0: softmax (warps 0..3; lane = key 32 w + lane).
// =====================================================================================================================
// The CTA's static item's Q^T by WG0 + WG1 (both idle until QK(0)), split by head: WG1 (thread 32 q
// + lane, kN = 3) polls the heads q, q + 4 and q + 16 (heads 0 .. 7, among them the main heads 0 ..
// 5 QKFIN finishes last, and the tail heads 16 .. 19), WG0 (thread 32 warp + lane, kN = 2) the
// heads 8 + warp and 12 + warp (heads 8 .. 15), record i < kN of head h_first + 4 i (i < 2) or
// h_first + 16 (i = 2), each thread lane `lane` of its heads' records: every first load issued
// before the first tag check, then every still-missing record re-polled each round (one L2 round
// trip per round, no back-off sleep); the valid rows only (QKFIN's setup wrote the padding rows,
// before the QKFIN -> ITEM boundary both warpgroups' bar.sync passed), then each thread's proxy
// fence and its q_full[1] arrival (count 256)
template <class C, int kN>
__device__ __forceinline__ void item_q8_poll(const ItemArgs &a, const Smem<C> &sm, int unit,
                                             int h_first, int lane) {
  static_assert(C::kNQ == 1 && kLayerHeadsMax <= 20 && kLayerMainHeads == 16,
                "Q8 records: WG1 heads 0 .. 7 and 16 .. 19, WG0 8 .. 15");
  const uint32_t qt = sm.qt_s(0);
  uint64_t qlo[kN], qhi[kN];
  const uint8_t *rec[kN];
  uint32_t tag[kN];
  bool miss[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const int h = (i < 2 ? h_first + 4 * i : h_first + 16);
    const bool tl = h >= kLayerMainHeads;
    rec[i] = (tl ? a.arena_tail : a.arena_main) +
             arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), lane);
    tag[i] = tl ? a.tail_epoch : a.epoch;
    qlo[i] = 0u;
    qhi[i] = 0u;
    if (h < a.heads)
      ld_rec_gpu(rec[i], qlo[i], qhi[i]);
  }
#pragma unroll
  for (int i = 0; i < kN; ++i)
    miss[i] =
        (i < 2 ? h_first + 4 * i : h_first + 16) < a.heads && uint32_t(qhi[i] >> 32) != tag[i];
  for (;;) {
    bool any = false;
#pragma unroll
    for (int i = 0; i < kN; ++i)
      any |= miss[i];
    if (!any)
      break;
#pragma unroll
    for (int i = 0; i < kN; ++i)
      if (miss[i])
        ld_rec_gpu(rec[i], qlo[i], qhi[i]);
#pragma unroll
    for (int i = 0; i < kN; ++i)
      if (miss[i])
        miss[i] = uint32_t(qhi[i] >> 32) != tag[i];
  }
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const int h = (i < 2 ? h_first + 4 * i : h_first + 16);
    if (h < a.heads)
      sts_64(qt + qt_off(h, C::kNCol, lane >> 1) + 8u * uint32_t(lane & 1),
             make_uint2(uint32_t(qlo[i]), uint32_t(qlo[i] >> 32)));
  }
  fence_proxy_async_smem();
  mbar_arrive(sm.bar(kBQFullWg1));
}
template <class C>
__device__ void softmax_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                             int lane, int cta) {
  static_assert(live_cols_path<C>(), "the layer item's live-column softmax only");
  const int key = warp * 32 + lane, e = key >> 4, r = key & 15;
  // The CTA's static item (its first item, tiles j < n_plan) is read from its plan, not from the
  // slot's tile info: the block id of the thread's entry (ent_blk, plan_selection's padded list),
  // the selection count (plan_fl()[3]) and the request's past give the same values the producer
  // writes into the tile info (issue_tile), so these tiles need no panel_full wait and no tile-info
  // read (WG0 reads S^T only, after s_full). The plan was written by the producer group before its
  // QKFIN -> ITEM bar.arrive (phase_item_preplan), which this warpgroup's bar.sync there acquires,
  // and is rewritten only by a claimed item's plan_selection, which no call of this instance makes
  // (tp7m_policy::static_items_fit: the CTA's claim fails). The tile after the static item (the end
  // marker, or a claimed item's first tile) and every later tile take the tile-info path below.
  uint32_t n_plan = 0u;
  int p_ent = 0, p_unit = 0, p_g = 0, p_req = 0, p_tok = 0, p_past = 0;
  static_assert(::m3ia::tp7m_policy::static_items_fit(),
                "every item of the instance is static (the plan stays)");
  const int sitem = ::m3ia::tp7m_policy::static_item_of_cta(a.n_tokens, cta);
  if (sitem >= 0) {
    p_unit = sitem / a.G;
    p_g = sitem - p_unit * a.G;
    p_req = p_unit / kTokPerReq;
    p_tok = p_unit - p_req * kTokPerReq;
    p_past = a.past[p_req];
    const int nsel = min(arena::sel_count(uint32_t(sm.plan_fl()[3])), kSelMax);
    const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
    const int t0 = seg_bound(p_g, ntile_all), t1 = seg_bound(p_g + 1, ntile_all);
    n_plan = uint32_t(t1 - t0);
    p_ent = t0 * kTileBlocks + e;
  }
  if (n_plan > 0u) // WG0's share of the static item's Q^T (heads 8 .. 15, item_q8_poll)
    item_q8_poll<C, 2>(a, sm, p_unit, 8 + warp, lane);
  // the tile loop's body once per kind of tile: the plan loop below (the CTA's static item: tiles j
  // < n_plan, read from the plan; its compiled body holds no tile-info path) and the general loop
  // after it (the end marker and any later tile), so that the per-tile code of the plan tiles is
  // not interleaved with the tile-info and end-marker blocks; the same operations in the same order
  // per tile (the static item's merge after its last tile's p_full, after the plan loop)
  const auto tile_body = [&](uint32_t j, auto plan_c) -> bool {
    const int slot = int(j % uint32_t(C::kPanelSlots)), b = int(j % uint32_t(C::kNB));
    // buffer b of tile j - kNB merged (its P^T, sums, mc, coefficients and header read by PV /
    // WG1): the s_full(j) wait below covers it (s_full counts WG1's arrivals for tile j - kNB,
    // kSFullLayerArrivals), so only the end marker waits o_free here
    const uint32_t ofree_par = ((j / uint32_t(C::kNB)) - 1u) & 1u;
    constexpr bool kPlanTile = decltype(plan_c)::value;
    const bool from_plan = kPlanTile; // the plan loop (true) or the general loop (false)
    int flags, past, blk, tunit, hdr_g, hdr_req, hdr_tok;
    if constexpr (kPlanTile) {
      flags = (j == 0u ? kFirst : 0) | (j + 1u == n_plan ? kLast : 0);
      blk = sm.ent_blk()[p_ent + int(j) * kTileBlocks];
      past = p_past;
      tunit = p_unit;
      hdr_g = p_g;
      hdr_req = p_req;
      hdr_tok = p_tok;
    } else {
      mbar_wait(sm.bar(kBPanelFull + slot), (j / uint32_t(C::kPanelSlots)) & 1u);
      const TileInfo &ti = *sm.info(slot);
      flags = ti.flags;
      if ((flags & kEnd) && j >= uint32_t(C::kNB))
        mbar_wait(sm.bar(kBOFree + b), ofree_par);
      if (flags & kEnd) {
        if (warp == 0 && lane == 0)
          sm.hdr(b)->flags = kEnd;
        __syncwarp();
        if (lane == 0)
          mbar_arrive(sm.bar(kBPFull + b));
        return true;
      }
      past = ti.past;
      blk = ti.blk[e];
      tunit = ti.unit;
      // the item header's tile info fields in registers (the slot's tile info is stable until
      // panel_empty of this tile), so the mask and the header stores before p_full do not reload
      // them behind the waits and the proxy fence
      hdr_g = ti.g;
      hdr_req = ti.req;
      hdr_tok = ti.tok;
      // the warp's last read of the slot's tile info is above (every later use is a register); lane
      // 0's release arrival on the slot's panel_empty (one of kPanelEmptyLayerArrivals), behind the
      // warp barrier, orders the warp's reads before the producer's rewrite of the tile info for
      // tile j + kPanelSlots
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(kBPanelEmpty + slot));
    }
    const int pos = blk * kBlockRows + r;
    const bool key_ok = blk >= 0 && pos <= past + kTokPerReq - 1;
    // S^T's tensor memory address, the P^T base and the key's validity for the token formed before
    // the s_full wait in the source and pinned there by an empty volatile asm (ptxas may still
    // schedule part of this arithmetic after the wait)
    uint32_t s_t = tmem_at(tmem + C::tm_s(b), warp, 0u);
    uint32_t pt = sm.pt_s(b);
    uint32_t tokv = (key_ok && pos <= past + hdr_tok) ? 1u : 0u;
    asm volatile("" : "+r"(s_t), "+r"(pt), "+r"(tokv));
    mbar_wait(sm.bar(kBSFull + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    float p[kLiveCols]; // the key's FP32 p of the 20 columns (the column sums after the p_full
                        // arrival)
    // Layer token item: S^T columns 0..19 only (heads <= kLayerHeadsMax = 20 for every call). The
    // padding columns (heads <= i < 20: no head on the rank, zero Q^T rows, so S = 0) are masked
    // by the key's token validity only (below): for a valid key their p is 1 and their P^T code
    // 0x38 (E4M3 1.0), not a masked 0 code; no output reads a padding column. The valid columns'
    // P^T and mc do not depend on the padding columns: the column maxima by warp reductions (a
    // maximum of non-NaN values is exact in any order); the column sums l (and through them the
    // coefficients) are the FP32 sums of the columns' own p (xreduce32, below).
    float s[kLiveCols];
    {
      // the 20 live columns by an x4 load (columns 16 .. 19) and then an x16 load (columns 0 ..
      // 15) in one asm statement, both in flight before the one wait. As two statements in the
      // order x16, x4, ptxas gives the x4 load the x16 load's destination registers and moves the
      // masking of columns 0 .. 3 between them, so the x4 load issues only after the x16 load has
      // landed (two TMEM load latencies in series on the softmax chain); here both loads issue
      // back to back into distinct registers. Only the 20 live columns are read.
      static_assert(kLiveCols == 20, "columns 0 .. 15 and 16 .. 19");
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%16,%17,%18,%19}, [%21];\n\t"
                   "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%20];"
                   : "=f"(s[0]), "=f"(s[1]), "=f"(s[2]), "=f"(s[3]), "=f"(s[4]), "=f"(s[5]),
                     "=f"(s[6]), "=f"(s[7]), "=f"(s[8]), "=f"(s[9]), "=f"(s[10]), "=f"(s[11]),
                     "=f"(s[12]), "=f"(s[13]), "=f"(s[14]), "=f"(s[15]), "=f"(s[16]), "=f"(s[17]),
                     "=f"(s[18]), "=f"(s[19])
                   : "r"(s_t), "r"(s_t + 16u));
      // a static-item tile (no tile-info read): the warp's arrival on the slot's panel_empty (one
      // of kPanelEmptyLayerArrivals) after s_full, i.e. after QK(j) and so after the producer
      // filled the slot for tile j (the issuer waited its panel_full), so it counts in tile j's
      // phase of the slot; issued in the S^T loads' shadow rather than between the s_full wait
      // and them (the slot's rewrite, tile j + kPanelSlots, is far behind)
      if (from_plan && lane == 0)
        mbar_arrive(sm.bar(kBPanelEmpty + slot));
      tc_ld_wait();
    }
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBSFree + b));
    const bool tok_ok =
        tokv != 0u; // the token (plan or tile info), formed before the s_full wait (above)
    // per buffer b: the maxima (red(0, b)) are rewritten two tiles later only after every warp
    // passed the next tile's barrier (after its reads); the sums (red(1, b)) and mc (lse(b)) of
    // tile j - kNB are read by WG1 before its s_full arrival for that tile, which this loop waits
    // (s_full(j), above) before it stores tile j's
    float *rmax = sm.red(0, b);
    float cm[kLiveCols];
    // the key's validity for the token (tok_ok) masks every live column: a key that is not valid
    // for the token gives -inf in each of them. The padding columns (heads <= i < kLiveCols: no
    // head on this rank; their Q^T rows are zero, so their S entries are 0) are not masked per
    // key besides: each column's maximum, exponentials, P^T codes, sums, PV column, coefficients
    // and records are its own, and no output reads a padding column (the stash, the segment
    // records, the merge and the O image test col_valid; a padding head slot's O image is zero
    // codes), so the valid columns do not depend on them. The mask is skipped when every key of
    // the warp is valid for the token (a warp vote: every key below the step's block), which is
    // every tile but the one holding the step's own block.
    static_assert(kLayerMainHeads == 16 && kLiveCols == 20,
                  "16 main-head columns of the 20 live columns");
    if (!__all_sync(0xffffffffu, tok_ok)) {
#pragma unroll
      for (int i = 0; i < kLiveCols; ++i)
        s[i] = tok_ok ? s[i] : -INFINITY;
    }
#pragma unroll
    for (int i = 0; i < kLiveCols; ++i)
      cm[i] = warp_max(s[i]); // every live column's maximum (of the key-masked entries)
    if (lane == 0) {
#pragma unroll
      for (int q = 0; q < kLiveCols / 4; ++q)
        *reinterpret_cast<float4 *>(rmax + warp * 32 + 4 * q) =
            make_float4(cm[4 * q], cm[4 * q + 1], cm[4 * q + 2], cm[4 * q + 3]);
    }
    named_sync(kBarWg0, 128);
    const float m =
        fmaxf(fmaxf(rmax[lane], rmax[32 + lane]), fmaxf(rmax[64 + lane], rmax[96 + lane]));
    // mc = RN(m c): c > 0 (the softmax scale times log2 e), so a column without a valid key (m =
    // -inf) gets -inf from the product itself, with no select
    const float mc = __fmul_rn(m, a.c);
    // mc of columns 0..19 to every lane through the warp's own 32 floats (red(2, 0)), read back
    // as 5 broadcast float4
    float4 *mcb = reinterpret_cast<float4 *>(sm.red(2, 0) + warp * 32);
    __syncwarp();
    // the exponent argument's subtrahend: a column without a valid key (mc = -inf) broadcasts +0,
    // so that every masked entry (s = -inf) gives RN(-inf - 0) = -inf and ex2(-inf) = +0 (the
    // whole-range kernel's p = 0 for a masked key) without a select; a column with one broadcasts
    // mc
    reinterpret_cast<float *>(mcb)[lane] =
        m == -INFINITY ? 0.f : mc; // (the test on m: off the product's latency)
    __syncwarp();
    uint32_t w[8]; // the P^T row's codes
    // (c, c) as the packed operand of the exponent arguments
    uint64_t cc;
    asm("mov.b64 %0, {%1, %1};" : "=l"(cc) : "f"(a.c));
#pragma unroll
    for (int i = 0; i < kLiveCols; i += 4) {
      const float4 m4 = mcb[i >> 2];
      // the argument RN(RN(s c) - mc) per entry (masked: -inf), column pairs (i, i + 1) and (i + 2,
      // i + 3) as one mul.rn.f32x2 and one sub.rn.f32x2 each (each element the IEEE mul.rn /
      // sub.rn of __fmul_rn / __fsub_rn: bitwise the scalar form), then p = ex2.approx.ftz.f32 of
      // each (tc_exp2)
#pragma unroll
      for (int t = 0; t < 4; t += 2) {
        uint64_t sp, np, xp, ep;
        asm("mov.b64 %0, {%1, %2};" : "=l"(sp) : "f"(s[i + t]), "f"(s[i + t + 1]));
        asm("mov.b64 %0, {%1, %2};"
            : "=l"(np)
            : "f"(t == 0 ? m4.x : m4.z), "f"(t == 0 ? m4.y : m4.w));
        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(xp) : "l"(sp), "l"(cc));
        asm("sub.rn.f32x2 %0, %1, %2;" : "=l"(ep) : "l"(xp), "l"(np));
        float e0, e1;
        asm("mov.b64 {%0, %1}, %2;" : "=f"(e0), "=f"(e1) : "l"(ep));
        p[i + t] = tc_exp2(e0);
        p[i + t + 1] = tc_exp2(e1);
      }
      // P = E4M3 of the four FP32 p (cvt.rn.satfinite.e4m3x2.f32 per pair, the whole-range kernel's
      // codes) as one word of four E4M3 bytes (byte k = column i + k)
      w[i >> 2] = e4m3x4_from_f32(p[i], p[i + 1], p[i + 2], p[i + 3]);
    }
    w[5] = 0u;
    w[6] = 0u;
    w[7] = 0u;
    // buffer b of tile j - kNB was read out by WG1 and PV(j - kNB): s_full(j), waited above,
    // counts WG1's arrivals for that tile (kSFullLayerArrivals), so no o_free wait here
    if (warp == 0 && lane < kLiveCols)
      sm.lse(b)[lane] = mc; // WG1's coefficients (the true mc)
    sts_128(pt + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
    sts_128(pt + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
    fence_proxy_async_smem(); // this thread's P^T rows before the PV MMAs
    // a static-item tile's header is not stored: WG1 reads the header only for tiles after the
    // static item (merge_loop_live: its plan tiles' header fields come from the plan), so these
    // stores would be dead and lie on warp 0's path to the p_full arrival; every other tile stores
    // it
    if (warp == 0 && lane == 0 && !from_plan) {
      ItemHdr *hd = sm.hdr(b);
      hd->flags = flags;
      hd->unit = tunit;
      hd->g = hdr_g;
      hd->req = hdr_req;
      hd->tok = hdr_tok;
    }
    __syncwarp();
    // lane 0's p_full arrival: publishes the warp's P^T rows and, for warp 0, mc and (a tile after
    // the static item) the item header
    if (lane == 0)
      mbar_arrive(sm.bar(kBPFull + b));
    // l's warp part, after the p_full arrival (off the P -> PV chain; only WG1 warp 5's running
    // sum W reads it): the key's 20 FP32 p (the columns 20 .. 31 of the transposed sum are zero
    // and are not stored), summed over the warp's 32 keys by xreduce32
    // (lane L ends with column L's sum; the lane-bit order 16, 8, 4, 2, 1 of the whole-range
    // kernel). Lanes < kLiveCols store their column's sum into the warp's row of red(1, b) (free:
    // WG1 warp 5 read tile j - kNB's sums before its s_full arrival for that buffer, waited
    // above), then the warp barrier and lane 0's l_full arrival (its release orders every lane's
    // store before WG1 warp 5's generic loads after its l_full wait)
    float x[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      x[i] = i < kLiveCols ? p[i] : 0.f;
    const float lpart = xreduce32<false>(x, lane);
    if (lane < kLiveCols)
      sm.red(1, b)[warp * 32 + lane] = lpart;
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBLFull + b));
    // the item's last tile: wait for WG1's item end (kBarMrg: WG1 stored the stash, or the
    // records, and set fl[2]), then take half of the token's segment merge when the item is the
    // token's segment 0 (fl[2]; WG1 holds no WG0 resource meanwhile: its tile needs only this
    // p_full and these sums)
    if (!kPlanTile && (flags & kLast)) {
      named_sync(kBarMrg, 256);
      if (sm.flags()[2])
        merge_segments_layer<C, 256>(a, tunit, 32 * warp + lane, kBarMrg);
    }
    return false;
  };
  uint32_t j = 0;
#pragma unroll 1
  for (; j < n_plan; ++j)
    tile_body(j, std::true_type{});
  if (n_plan >
      0u) { // the static item's last tile (kLast): the token's merge as in the general loop
    named_sync(kBarMrg, 256);
    if (sm.flags()[2])
      merge_segments_layer<C, 256>(a, p_unit, 32 * warp + lane, kBarMrg);
  }
#pragma unroll 1
  for (;; ++j)
    if (tile_body(j, std::false_type{}))
      break;
}

// One lane of the (fully active) warp, elect.sync: true on exactly one lane.
__device__ __forceinline__ bool elect_one_lane() {
  uint32_t e;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(e));
  return e != 0u;
}
// Layer live-column path: the QK issuer as a whole warp (warp 11): every lane walks the tiles (the
// waits and, except on the static item's tiles, the tile-info reads), one elected lane issues each
// tile's QK MMAs and its commits (elect.sync of the full warp: always the same lane, so every
// commit tracks all of that lane's MMAs, as with one fixed issuing lane; the descriptors go to
// uniform registers, as for the PVs of merge_loop_live). The warp's tile-info reads (flags, qb) are
// released to the producer by lane 0's panel_empty arrival behind a warp barrier (the issuer's one
// arrival of kPanelEmptyLayerArrivals, after the tile's MMA issue); the waits, MMAs and commits and
// their order are those of a lane-0 issuer.
template <class C>
__device__ void issuer_loop_warp(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int lane,
                                 int cta) {
  static_assert(live_cols_path<C>(), "the live-column path's QK issuer");
  constexpr uint32_t kIdQk = idesc_f8(128, kLiveNMma, false, false);
  uint32_t qi = 0;
  // the Q^T buffer 0 address once per thread, through an opaque move: ptxas otherwise
  // re-materializes the shared base (S2R SR_CgaCtaId, shift, add) inside every tile's issue
  uint32_t qt0;
  asm("mov.b32 %0, %1;" : "=r"(qt0) : "r"(sm.qt_s(0)));
  // one Q^T buffer in the layer (kNQ = 1, so the tile's qb is 0): a tile's QK descriptors depend on
  // its panel slot alone, formed at the top of its iteration, before the panel_full and s_free
  // waits, so that the elected lane issues the MMAs right after them
  static_assert(C::kNQ == 1, "the layer item's one Q^T buffer");
  const uint64_t db0 = desc_q(qt0, C::kNCol, 0);
  // the static item's tile count from its plan (as merge_loop_live's n_plan): its tiles' flags
  // (first, last) and qb (kQByWg1) follow from the tile index, so their QK waits for no tile-info
  // load (the producer writes the same values); the end marker and any later item's tiles read the
  // tile info
  uint32_t n_plan = 0u;
  {
    const int sitem = ::m3ia::tp7m_policy::static_item_of_cta(a.n_tokens, cta);
    if (sitem >= 0) {
      const int g = sitem - (sitem / a.G) * a.G;
      const int nsel = min(arena::sel_count(uint32_t(sm.plan_fl()[3])), kSelMax);
      const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
      n_plan = uint32_t(seg_bound(g + 1, ntile_all) - seg_bound(g, ntile_all));
    }
  }
#pragma unroll 1
  for (uint32_t j = 0;; ++j) {
    const int slot = int(j % uint32_t(C::kPanelSlots)), b = int(j % uint32_t(C::kNB));
    // the two step-0 descriptors only (the eight K32 steps at constant offsets, desc_add at the
    // issue), pinned before the tile's waits by an empty volatile asm (formed in the waits' shadow)
    uint64_t da = desc_k_panel(sm.panel_s(slot), 0), dbq = db0;
    asm volatile("" : "+l"(da), "+l"(dbq));
    // s_free (WG0 read tile j - kNB) before panel_full, the later event; also at the end marker
    if (j >= uint32_t(C::kNB))
      mbar_wait(sm.bar(kBSFree + b), ((j / uint32_t(C::kNB)) - 1u) & 1u);
    mbar_wait(sm.bar(kBPanelFull + slot), (j / uint32_t(C::kPanelSlots)) & 1u);
    const TileInfo &ti = *sm.info(slot);
    const bool plan_tile = j < n_plan;
    const int flags =
        plan_tile ? ((j == 0u ? kFirst : 0) | (j + 1u == n_plan ? kLast : 0)) : ti.flags;
    if (flags & kEnd)
      break;
    const int qbf = plan_tile ? kQByWg1 : ti.qb, qb = qbf & (kQByWg1 - 1);
    if (flags & kFirst) {
      if (qbf & kQByWg1) { // the static item's Q^T by WG0 + WG1 (q_full[1], one phase per call)
        mbar_wait(sm.bar(kBQFullWg1), 0u);
      } else {
        mbar_wait(sm.bar(kBQFull + qb), (qi / uint32_t(C::kNQ)) & 1u);
        ++qi;
      }
    }
    if (elect_one_lane()) {
      tc_fence_after();
#pragma unroll
      for (int k = 0; k < 8; ++k)
        mma_ss(tmem + C::tm_s(b),
               desc_add(da, uint32_t(k >> 1) * kRegionBytes + uint32_t(k & 1) * 32u),
               desc_add(dbq, uint32_t(k >> 2) * uint32_t(C::kNCol) * 128u + uint32_t(k & 3) * 32u),
               kIdQk, k > 0);
      tc_commit(sm.bar(kBSFull + b));
      // the QK's own completion on the slot's panel_empty (its K panel reads), besides the PV's
      // commits by WG1 warps 6, 7
      tc_commit(sm.bar(kBPanelEmpty + slot));
      if (flags & kLast)
        tc_commit(sm.bar(kBQEmpty + qb));
    }
    // the warp's tile-info release (lane 0 behind the warp barrier that follows every lane's reads
    // of flags and qb) after the tile's MMA issue, not before its waits: the slot's rewrite (tile j
    // + kPanelSlots) is far behind, and no wait of this iteration depends on it
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBPanelEmpty + slot));
  }
}
// The live merge's update of an accumulator pair, acc = fma(c, p, acc k), in two halves: (a0, a1) =
// (a0 k0, a1 k1) as one mul.rn.f32x2 (before the tile's O^T is loaded), then (a0, a1) = (fma(c0,
// p0, a0), fma(c1, p1, a1)) as one fma.rn.f32x2: each element the IEEE mul.rn, then fma.rn, so
// bitwise the scalar fmaf(c, p, __fmul_rn(a, k)).
__device__ __forceinline__ void merge_mul_f32x2(float &a0, float &a1, float k0, float k1) {
  uint64_t A, K, T;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(K) : "f"(k0), "f"(k1));
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(T) : "l"(A), "l"(K));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a0), "=f"(a1) : "l"(T));
}
__device__ __forceinline__ void merge_fma_f32x2(float &a0, float &a1, float c0, float c1, float p0,
                                                float p1) {
  uint64_t A, C, P;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(C) : "f"(c0), "f"(c1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(P) : "f"(p0), "f"(p1));
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(A) : "l"(C), "l"(P), "l"(A));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a0), "=f"(a1) : "l"(A));
}
// The live-column merge loop (layer token item) as an outer loop over the CTA's items and an inner
// loop over an item's tiles: the inner loop body holds the per-tile work only (PV issue,
// coefficients, O^T loads, accumulator FMAs, o_free); the item's last tile leaves it after its
// FMAs, and its segment record stores, o_free arrival, segment arrival and the token's merge follow
// the inner loop, outside the per-tile code. The record stores of the last tile precede its o_free
// arrival and its segment arrival.
template <class C>
__device__ void merge_loop_live(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                                int lane, int cta) {
  static_assert(live_cols_path<C>(), "the layer live-column path");
  const int q = warp - 4;
  const int d128 = 32 * q + lane;
  int *fl = sm.flags();
  float st_m = -INFINITY, st_w = 0.f, lse_fin = -INFINITY;
  // The tile's coefficients are formed once, by warp 5 (q == 1: no PV half to issue), into buffer
  // b's coefficient area sm.coef(b) (512 B): column pair m = (2 m, 2 m + 1) as one float4 {a 2m, a
  // 2m+1, c 2m, c 2m+1} at float 4 m (the f32x2 operands), the item's last tile's W at float 40
  // + col and lse at float 60 + col; warp 5 releases them on coef_full(b) (count 1), which warps 4,
  // 6 and 7 wait. Only warp 5 keeps the running state (st_m, st_w).
  constexpr int kCoefQ = 1, kCoefW = 40, kCoefL = 60;
  const int hh64 = lane >> 4, d64s = 128 + 16 * q + (lane & 15);
  float ac[16] = {}, acb[4] = {}, ac64s[10] = {};
  // the P^T buffer 0 address once per thread, through an opaque move: ptxas otherwise
  // re-materializes the shared base (S2UR SR_CgaCtaId, shift, add) in every tile, for the tile's PV
  // descriptor
  uint32_t pt0;
  asm("mov.b32 %0, %1;" : "=r"(pt0) : "r"(sm.pt_s(0)));
  // the buffers are free before the first tiles: this warp's arrival on s_full of tiles 0 .. kNB -
  // 1 (phase 0)
  if (lane == 0) {
#pragma unroll
    for (int bb = 0; bb < C::kNB; ++bb)
      mbar_arrive(sm.bar(kBSFull + bb));
  }
  // the CTA's static item (its first item, tiles j < n_plan) from its plan, as in softmax_loop: the
  // item header of such a tile (flags, unit, g, req, tok) is formed in registers, the header WG0
  // stores is read only for the tile after it (the end marker, or a claimed item's tile), so the PV
  // issue after p_full does not wait for a header load
  uint32_t n_plan = 0u;
  int p_unit = 0, p_g = 0, p_req = 0, p_tok = 0;
  {
    static_assert(::m3ia::tp7m_policy::static_items_fit(),
                  "every item of the instance is static (the plan stays)");
    const int sitem = ::m3ia::tp7m_policy::static_item_of_cta(a.n_tokens, cta);
    if (sitem >= 0) {
      p_unit = sitem / a.G;
      p_g = sitem - p_unit * a.G;
      p_req = p_unit / kTokPerReq;
      p_tok = p_unit - p_req * kTokPerReq;
      const int nsel = min(arena::sel_count(uint32_t(sm.plan_fl()[3])), kSelMax);
      const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
      n_plan = uint32_t(seg_bound(p_g + 1, ntile_all) - seg_bound(p_g, ntile_all));
    }
  }
  if (n_plan > 0u) // WG1's share of the static item's Q^T (heads 0 .. 7 and 16 .. 19; item_q8_poll)
    item_q8_poll<C, 3>(a, sm, p_unit, q, lane);
  uint32_t j = 0;
  // the buffer of the previous tile whose o_free / s_full arrivals are still due (-1: none): a tile
  // other than the item's last releases its buffer at the top of the next tile, after that tile's
  // PV descriptors
  int pb = -1;
#pragma unroll 1
  for (;;) { // items
    int b = 0;
    ItemHdr hd{};
    bool end = false;
#pragma unroll 1
    for (;; ++j) { // the item's tiles
      b = int(j % uint32_t(C::kNB));
      // tile j's PV descriptors (they depend on j only: the panel slot and P^T buffer), formed
      // before the p_full wait so that the issuing warps' elected lanes issue the MMAs right after
      // it (the step-0 descriptors, every K32 step at a constant offset: desc_add)
      const int pslot = int(j % uint32_t(C::kPanelSlots));
      const uint32_t ppanel = sm.panel_s(pslot), pptb = pt0 + uint32_t(b) * C::kPtBytes;
      // the issuing warp's operands (warp 6: the M128 half, warp 7: the M64 half; q is the warp's
      // constant) are selected here and pinned before the p_full wait by an empty volatile asm that
      // reads and redefines them (volatile asm statements keep their order), so that ptxas forms
      // them in the wait's shadow, not between the wait and the MMA issue
      uint64_t dvs = q == 2 ? desc_v_panel(ppanel, 1, 0) : desc_v_panel(ppanel, 3, 0),
               dp = desc_p(pptb, 0);
      uint32_t pdst = tmem + (q == 2 ? C::tm_o128(b) : C::tm_o64(b));
      asm volatile("" : "+l"(dvs), "+l"(dp), "+r"(pdst));
      // the previous tile's buffer read out (its tcgen05.ld waited and fenced, then the warp
      // barrier, at its end): o_free (the end marker's wait) and s_full of tile j + 1 (WG0's wait)
      if (pb >= 0 && lane == 0) {
        mbar_arrive(sm.bar(kBOFree + pb));
        mbar_arrive(sm.bar(kBSFull + pb));
      }
      pb = -1;
      mbar_wait(sm.bar(kBPFull + b), (j / uint32_t(C::kNB)) & 1u);
      if (j < n_plan) {
        hd.flags = (j == 0u ? kFirst : 0) | (j + 1u == n_plan ? kLast : 0);
        hd.unit = p_unit;
        hd.g = p_g;
        hd.req = p_req;
        hd.tok = p_tok;
      } else {
        hd = *sm.hdr(b);
        if (hd.flags & kEnd) {
          end = true;
          break;
        }
      }
      const bool first = (hd.flags & kFirst) != 0, last = (hd.flags & kLast) != 0;
      // PV(j), issued here at once (warp 6 lane 0 the M128 half, warp 7 lane 0 the M64 half):
      // P^T(j) is published (p_full above); its panel landed and QK(j) completed before s_full(j),
      // which the softmax waited before its p_full; O^T buffer b was read out by this warpgroup's
      // tile j - 2 (program order). The commits track this thread's MMAs: o_full(b) for the merge,
      // panel_empty(slot) for the producer (QK(j), the panel's other reader, completed before
      // p_full(j)).
      // The PV's two halves on two warps (warp 6: the M128 MMAs of dims 0..127, warp 7: the M64
      // MMAs of dims 128..191; disjoint accumulators), each committing to o_full(b) (count 2) and
      // the slot's panel_empty (two of kPanelEmptyLayerArrivals), so that each warp's issue before
      // its coefficients is half of the PV's; warps 6 and 7 run on SM sub-partitions 2 and 3 (warp
      // w on w % 4): sub-partition 0 holds gather producer warp 8 (the tile info writer) and
      // sub-partition 3 the QK issuer, which is mostly suspended in its waits
      if (q >= 2) {
        // the whole warp forms the (warp-uniform) descriptors and one elected lane issues: the
        // operands stay in uniform registers (the same MMAs as one fixed lane issuing them; each
        // commit tracks that lane's own MMAs). Both halves through one code path, its operands
        // selected by the warp (warp 6: the M128 MMAs of dims 0 .. 127 into O^T 128, warp 7: the
        // M64 MMAs of dims 128 .. 191 into O^T 64), so that the tile loop's PV issue is one
        // instruction sequence
        constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
        constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
        const int slot = pslot;
        const bool m128 = q == 2;
        const uint64_t dv = dvs;
        const uint32_t dst = pdst;
        const uint32_t idv = m128 ? kIdPv128 : kIdPv64;
        if (elect_one_lane()) {
          tc_fence_after();
#pragma unroll
          for (int k = 0; k < 4; ++k)
            mma_ss(dst, desc_add(dv, uint32_t(k) * 2048u), desc_add(dp, uint32_t(k) * 1024u), idv,
                   k > 0);
          tc_commit(sm.bar(kBOFull + b));
          tc_commit(sm.bar(kBPanelEmpty + slot));
        }
      }
      __syncwarp();
      // the tile's coefficients from WG0's column sums l and maxima mc (published with p_full),
      // column = lane, by WG1 warp 5 for the warpgroup (coef_full) while the PV MMAs run (the
      // online softmax in the mc frame): a live tile (l >= 0.5, i.e. mc finite) gives Mn = max(M,
      // mc), a = ex2(M - Mn) (0 while M = -inf), c = ex2(mc - Mn), W = fma(l, c, W a), M = Mn; the
      // tile's O^T then enters as acc = fma(c, O^T, acc a): the same function as the per-tile
      // normalized form (b bf16(O^T / l) with b = l ex2(mc - Mn)) without its reciprocal, logarithm
      // and bf16 rounding. A dead tile keeps the state (a = 1, c = 0); the item's first tile starts
      // from acc = 0 (a = 0).
      // mc of tile j: published with P^T by the p_full arrival waited above; WG0's column sums l
      // with l_full (add_l)
      float *cb = reinterpret_cast<float *>(sm.coef(b));
      // warp 5's coefficients of the tile (lanes < kLiveCols), kept for its running sum W
      bool live = false;
      float ca = 1.f, cc = 0.f;
      // W = fma(l, c, RN(W a)) of tile j (warp 5, every lane waits l_full: no wait loop in a
      // divergent branch), l = the four WG0 warps' FP32 parts in the order ((w0 + w1) + w2) + w3:
      // at the item's last tile before the record values, at any other tile after this warp's
      // accumulator FMAs of the tile (W is read only by the next tile's update and at the item's
      // last tile)
      const auto add_l = [&]() {
        mbar_wait(sm.bar(kBLFull + b), (j / uint32_t(C::kNB)) & 1u);
        if (lane < kLiveCols) {
          const float *rs = sm.red(1, b);
          const float l = __fadd_rn(__fadd_rn(__fadd_rn(rs[lane], rs[32 + lane]), rs[64 + lane]),
                                    rs[96 + lane]);
          st_w = live ? fmaf(l, cc, __fmul_rn(st_w, ca)) : st_w;
        }
      };
      if (q == kCoefQ) {
        if (lane < kLiveCols) {
          const float mc = sm.lse(b)[lane];
          if (first) {
            st_m = -INFINITY;
            st_w = 0.f;
          }
          // live from the tile's column maximum, mc != -inf (a column with a valid key: its maximum
          // key's argument is RN(mc - mc) = 0, so its p is ex2(+0) and l >= 0.5; a column without
          // one: every entry -inf, mc = -inf, l = 0), so the coefficients' chain does not wait for
          // the four warps' sums (l feeds the running sum W only, add_l)
          live = mc != -INFINITY;
          const float mn = live ? fmaxf(st_m, mc) : st_m;
          // the coefficients in the whole-range kernel's merge_step form, FP32 arguments: ca = 1 if
          // st_m = mn, else ex2.approx.ftz.f32(RN(st_m - mn)); cc = 1 if mc = mn, else
          // ex2.approx.ftz.f32(RN(mc - mn)); mn is st_m or mc, so one exponential (tc_exp2) of
          // the other one's difference serves both; a column's first live tile: st_m = -inf, ca =
          // ex2(-inf) = 0, cc = 1; a dead tile keeps ca = 1, cc = 0 (its argument unused)
          const bool keep = st_m == mn;
          const float ex = tc_exp2(__fsub_rn(keep ? mc : st_m, mn));
          ca = live ? (keep ? 1.f : ex) : 1.f;
          cc = live ? (mc == mn ? 1.f : ex) : 0.f;
          st_m = mn;
          cb[(lane >> 1) * 4 + (lane & 1)] = first ? 0.f : ca;
          cb[(lane >> 1) * 4 + 2 + (lane & 1)] = cc;
        }
        if (last) { // the item's W and lse = RN(M + log2f(W)), during the PV
          add_l();
          if (lane < kLiveCols) {
            cb[kCoefW + lane] = st_w;
            lse_fin = merged_lse(st_m, st_w);
            cb[kCoefL + lane] = lse_fin;
          }
        }
        __syncwarp();
        if (lane ==
            0) // the coefficients of tile j (every lane's stores precede the warp barrier above)
          mbar_arrive(sm.bar(kBCoefFull + b));
      } else {
        // warp 5's coefficients of tile j (every lane waits: no wait loop in a divergent branch);
        // buffer b is rewritten for tile j + kNB only after p_full(j + kNB), which follows s_full(j
        // + kNB), i.e. this warp's arrival after its O^T loads of tile j (after its coefficient
        // loads, program order)
        mbar_wait(sm.bar(kBCoefFull + b), (j / uint32_t(C::kNB)) & 1u);
        if (last && lane < kLiveCols)
          lse_fin = cb[kCoefL + lane];
      }
      // the tile's coefficients (buffer b), two columns per 16-B load, before the o_full wait
      // (their shared memory round trip overlaps it)
      const float4 *k4 = reinterpret_cast<const float4 *>(cb);
      float4 kc[10], kc64[5];
#pragma unroll
      for (int i = 0; i < 10; ++i)
        kc[i] = k4[i];
#pragma unroll
      for (int i = 0; i < 5; ++i)
        kc64[i] = k4[5 * hh64 + i];
      // the accumulator's scale by a (merge_mul_f32x2) before the o_full wait: it needs the
      // coefficients only, so after the wait the tile's O^T enters with one fma.rn.f32x2 per
      // column pair (merge_fma_f32x2; bitwise the same result)
#pragma unroll
      for (int m = 0; m < 8; ++m)
        merge_mul_f32x2(ac[2 * m], ac[2 * m + 1], kc[m].x, kc[m].y);
#pragma unroll
      for (int m = 0; m < 2; ++m)
        merge_mul_f32x2(acb[2 * m], acb[2 * m + 1], kc[8 + m].x, kc[8 + m].y);
#pragma unroll
      for (int m = 0; m < 5; ++m)
        merge_mul_f32x2(ac64s[2 * m], ac64s[2 * m + 1], kc64[m].x, kc64[m].y);
      mbar_wait(sm.bar(kBOFull + b), (j / uint32_t(C::kNB)) & 1u);
      tc_fence_after();
      const uint32_t o128 = tmem_at(tmem + C::tm_o128(b), q, 0u),
                     o64 = tmem_at(tmem + C::tm_o64(b), q, 0u);
      float pv[16], pvb[4], qa[8], qb[2];
      tmem_ld_x16(o128, pv);
      tmem_ld_16x2<8, 10>(o64, qa); // columns 0..7 | 10..17
      tmem_ld_x4(o128 + 16u, pvb);
      tmem_ld_16x2<2, 10>(o64 + 8u, qb); // columns 8, 9 | 18, 19
      tc_ld_wait();
      // acc = fma(c, O^T, acc a) per (dim, column), column pairs as f32x2 (bitwise the scalar form;
      // acc a made above)
#pragma unroll
      for (int m = 0; m < 8; ++m)
        merge_fma_f32x2(ac[2 * m], ac[2 * m + 1], kc[m].z, kc[m].w, pv[2 * m], pv[2 * m + 1]);
#pragma unroll
      for (int m = 0; m < 2; ++m)
        merge_fma_f32x2(acb[2 * m], acb[2 * m + 1], kc[8 + m].z, kc[8 + m].w, pvb[2 * m],
                        pvb[2 * m + 1]);
#pragma unroll
      for (int m = 0; m < 5; ++m) {
        const float p0 = m < 4 ? qa[2 * m] : qb[0], p1 = m < 4 ? qa[2 * m + 1] : qb[1];
        merge_fma_f32x2(ac64s[2 * m], ac64s[2 * m + 1], kc64[m].z, kc64[m].w, p0, p1);
      }
      if (last)
        break; // the item's end follows the tile loop
      if (q == kCoefQ)
        add_l(); // tile j's l into W, before this warp's s_full arrival for buffer b (top of the
                 // next tile)
      tc_fence_before();
      __syncwarp();
      pb = b; // buffer b read out: its o_free and s_full arrivals at the top of the next tile
              // (above)
    }
    if (end)
      break;
    // the item's last tile j: its segment record, the tile's o_free arrival, the segment arrival
    // and the merge
    {
      // Segment 0 merges its own stash; the other segment publishes those same rounded values.
      const uint32_t sts = sm.panel_s(C::kRingPanels);
      auto *stash = reinterpret_cast<uint16_t *>(kItemDyn + C::kXPanelOff);
      const float *weights = reinterpret_cast<const float *>(sm.coef(b)) + kCoefW;
#pragma unroll
      for (int m = 0; m < kLiveCols; ++m) {
        const float acc = m < 16 ? ac[m < 16 ? m : 0] : acb[m < 16 ? 0 : m - 16];
        stash[m * kVDim + d128] = f32_to_bf16_bits(merged_value(acc, weights[m]));
      }
#pragma unroll
      for (int m = 0; m < 10; ++m) {
        const int col = 10 * hh64 + m;
        stash[col * kVDim + d64s] = f32_to_bf16_bits(merged_value(ac64s[m], weights[col]));
      }
      if (hd.g == 0) {
        // segment 0 (the token's merger): its record values into its stash; no records (no other
        // item reads segment 0's, and their stores would only lengthen the O image release's wait
        // for the SM's outstanding stores); every live column's values are stashed (padding columns
        // included: the merge reads a stash column only when it is valid, merge_segments_tasks), so
        // the stores carry no per-column predicate (made above, before the divisions)
        if (q == 0 && lane < kLiveCols)
          sts_f32(sts + kSegStashLseOff + 4u * uint32_t(lane), lse_fin);
        if (q == 0 && lane == 0)
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(sts + kSegStashGOff), "r"(hd.g) : "memory");
      } else {
        // Each warp publishes its own contiguous groups of four dims after their stash stores.
        __syncwarp();
        const float *lsc = reinterpret_cast<const float *>(sm.coef(b)) + kCoefL;
        const uint32_t e = a.epoch, tag = rec_tag(e);
        constexpr int kRecPerColWarp = 12; // 8 M128 + 4 M64 records per column and warp
#pragma unroll 1
        for (int t = 0; t < (kLiveCols * kRecPerColWarp + 31) / 32; ++t) {
          const int rho = lane + 32 * t;
          const int col = rho / kRecPerColWarp, k = rho - col * kRecPerColWarp;
          const int rec = k < 8 ? 8 * q + k : 32 + 4 * q + (k - 8);
          if (rho < kLiveCols * kRecPerColWarp && col_valid<C>(col, a.heads)) {
            const uint2 w = lds_64(sts + uint32_t(col * kVDim + 4 * rec) * 2u);
            st_rec_gpu(seg_rec_at(a.pv_main, a.pv_tail, hd.unit, hd.g, col, rec), w.x, w.y, e, tag);
          }
        }
        if (q == 0 && lane < kLiveCols && col_valid<C>(lane, a.heads))
          st_rec_gpu(seg_lse_at(a.pv_main, a.pv_tail, hd.unit, hd.g, lane),
                     __float_as_uint(lsc[lane]), e, kSegLseMagic, tag);
      }
    }
    tc_fence_before();
    __syncwarp();
    if (lane == 0) { // buffer b read out (the item's last tile): o_free and s_full of tile j + kNB,
                     // as per tile
      mbar_arrive(sm.bar(kBOFree + b));
      mbar_arrive(sm.bar(kBSFull + b));
    }
    // the relaxed arrival (a count: no fence, nothing waits on the word); the item of the token's
    // segment 0 merges, with WG0 (its own segment from the stash, which kBarMrg orders before the
    // merge's reads; the others' records polled until their epoch and tag words are the call's)
    if (q == 0 && lane == 0) {
      red_relaxed_gpu_add(a.seg_cnt + hd.unit, 1u);
      fl[2] = hd.g == 0;
    }
    named_sync(kBarMrg, 256); // with WG0, which waits here after the item's last tile
    if (fl[2])
      merge_segments_layer<C, 256>(a, hd.unit, 128 + 32 * q + lane, kBarMrg);
    ++j;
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
  const Smem<C> sm{smem, ring};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < 4)
    softmax_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 8) {
    // the live-column path only (the layer configuration, the only one this kernel instantiates)
    static_assert(live_cols_path<C>(), "the layer item's live-column path only");
    merge_loop_live<C>(a, sm, tmem, warp, lane, cta);
  } else if (warp < 11)
    producer_loop<C>(a, sm, cta, grid, tid - 256);
  else
    issuer_loop_warp<C>(a, sm, tmem, lane, cta);
  __syncwarp();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
