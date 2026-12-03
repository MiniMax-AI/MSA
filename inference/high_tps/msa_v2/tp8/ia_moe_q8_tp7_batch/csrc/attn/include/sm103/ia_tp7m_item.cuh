#pragma once
// Transposed attention item of the multi-request TP7 attention (token item): columns = the 19
// heads of one token (32 with zero rows); tiles = consecutive 8 entries of the token's selection
// list, in list order.
// Per tile of 128 keys (8 blocks of 16 rows):
//   S^T [key 128][col N] = K . Q^T tcgen05.mma kind::f8f6f4 (E4M3, FP32), M128 x N x K256 (8 K32
//                                      steps); A = the K panel (K-major, 64-B swizzle), B = Q^T
//                                      (K-major, 128-B swizzle)
//   softmax per column: m = max over the valid keys (selection, causal: key position <= past + j),
//                      mc = RN(m c), p = ex2.approx(RN(S c) - mc), P = E4M3(p), l = sum of the
//                      unquantized p, live = l >= 0.5, inv = rcp.rn(l), lse = RN(mc + log2f(l))
//                      (dead tile: inv = 0, lse = -inf)
//   O^T [dim][col] = V^T . P^T dims 0..127 one M128 MMA, dims 128..191 one M64 MMA (Layout F, lanes
//                                      0..15 of each quarter), 4 K32 steps; A = the panel's value
//                                      columns (MN-major, 64-B swizzle), B = P^T (MN-major, 32-B
//                                      swizzle)
//   O_s = RN(O^T inv), FP32 (the tile's value enters the merge unrounded)
// Merge, per column, in tile order (and the same arithmetic for segment records in segment order):
//   state (M, W, acc); a dead tile leaves it; the first live tile sets M = lse, W = 1, acc = O_s; a
//   later live tile with Mn = max(M, lse), a = ex2(M - Mn) (1 if M = Mn), b = ex2(lse - Mn) (1 if
//   lse = Mn): W = RN(RN(W a) + b), acc = fma(b, O_s, RN(acc a)). The item's result, the unit's
//   segment record g (G = 1 included): O = bf16(div.rn(acc, W)) (0 if W = 0), lse = RN(M +
//   log2f(W)) (-inf if W = 0); the last of the G segment arrivals (atom.acq_rel on the unit's
//   counter, target G x use) merges records 0..G-1 in order with the same arithmetic and rounds the
//   token's O = div.rn(acc, W) to bf16 once. So the merge tree depends on the partition and G only,
//   never on placement or arrival order.
// Roles (384 threads): warps 0..3 = WG0 (softmax: lane = key, warp = key quarter); warps 4..7 = WG1
// (merge: lane = dim, warp = dim quarter; the running accumulator lives in tensor memory); warps
// 8..10 = the producer group (96 threads: item claim, plan, Q^T loads, panel gathers, K8
// injection); warp 11 lane 0 = the MMA issuer. A warp that executes .sync.aligned tcgen05
// instructions never holds a single-thread loop at the same time.
//
// Pipelines (phases derived from counts, every waiter at most one phase behind):
//   panel_full[s] / panel_empty[s]   producer -> issuer, WG0 (tile info) / issuer commit after the
//                                    tile's PV
//   q_full[q] / q_empty[q]           producer -> issuer / issuer commit after the item's last QK
//   s_full[b] / s_free[b]            issuer commit after QK / WG0 after its S^T loads
//   p_full[b]                        WG0 (P^T, coefficients, item header) -> issuer, WG1
//   o_full[b] / o_free[b] issuer commit after PV / WG1 after its O^T loads and accumulator stores
// WG0 writes buffer b of tile j only after o_free of tile j - kNB, so P^T and the coefficients are
// never overwritten under a reader.
//
// Named barriers: 3 = WG0 (128 threads), 4 = WG1 (128), 5 = producer group (96).
// Inputs and outputs are the layer's records:
//   selection  the token's kSelRecPerTok selection records (ia_m3_abi.h), polled until their tag is
//              the slot epoch; the entries in record order (owner-major) are the token's list;
//              logical block id = sel_block(owner, slot);
//   Q^T        the Q8 records of the token's heads (main arena: heads 16 rank + h; tail arena: 16
//              rank + h - 16), each record polled until its tag is its arena's epoch, its 8 codes
//              stored into Q^T;
//   K8 rows    the step's rows injected from the K8 records (tag = the slot epoch);
//   outputs    every item writes its result as segment record g (G = 1 included) in one kPvIn
//              slot (main heads in the main arena, tail heads h - 16 in the tail arena): BF16 O
//              [192] at pvin_off(tok, g, h), FP32 lse at byte 384 of that slot; the last of
//              the G arrivals on the token's kCntPvIn word merges the records in segment order and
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

constexpr int kHeadsMax = 19;  // heads of an attention rank (16 main + up to 3 tail)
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
  static constexpr uint32_t kHdrOff = kLseOff + uint32_t(kNB * kNCol) * 4u; // ItemHdr [kNB]
  static constexpr uint32_t kStateOff =
      kHdrOff + uint32_t(kNB) * 32u; // float M [kNCol], W [kNCol] (WG0 warp 0)
  static constexpr uint32_t kInfoOff = kStateOff + uint32_t(kNCol) * 8u; // TileInfo [kPanelSlots]
  static constexpr uint32_t kFlagOff = kInfoOff + uint32_t(kPanelSlots) * 128u; // int [16]
  static constexpr uint32_t kBarOff = kFlagOff + 64u;                           // mbarriers
  static constexpr uint32_t kPlanOff = kBarOff + 256u;
  // the item's block row addresses (u64) and block ids
  static constexpr uint32_t kPlanBytes = uint32_t(kSelMax) * 12u;
  static constexpr uint32_t kScratchEnd = kPlanOff + kPlanBytes;
  static_assert(kQtOff % 1024u == 0 && kPtOff % 1024u == 0 && kQtBytes % 1024u == 0 &&
                    kScratchEnd <= kOpScratchBytes,
                "item op scratch fits the 92 KiB op scratch");
};
using CfgTLayer = ItemCfg<32, 2, false, 2, 4, false, true>; // the layer kernel's token item

// barrier indices (8 B each at kBarOff)
constexpr int kBPanelFull = 0, kBPanelEmpty = 4, kBQFull = 8, kBQEmpty = 10, kBSFull = 12,
              kBSFree = 14, kBPFull = 16, kBOFull = 18, kBOFree = 20, kBCount = 22;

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
  const uint8_t *kpool;      // [pages][32 blocks][16 rows][256 B]
  const uint8_t *zero16;     // 16 readable bytes (address operand of zero-filled copies)
  uint32_t *seg_cnt;         // [N]: the kCntPvIn word of each token
  uint32_t *ticket;          // item claims
  // pipeline structure (scheduling only: results are bitwise independent of these)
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
__device__ __forceinline__ const uint8_t *k_block(const ItemArgs &a, int req, int blk) {
  const int row = a.req_id != nullptr ? a.req_id[req] : req;
  const int page = a.btab[size_t(row) * a.bt_pitch + (blk >> 5)];
  return a.kpool + (size_t(page) * 32 + size_t(blk & 31)) * kBlockRows * kKDim;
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
  __device__ uint32_t pt_s(int b) const {
    return smem_u32(base + C::kPtOff) + uint32_t(b) * C::kPtBytes;
  }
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
  __device__ float *state_m() const { return reinterpret_cast<float *>(base + C::kStateOff); }
  __device__ float *state_w() const {
    return reinterpret_cast<float *>(base + C::kStateOff) + C::kNCol;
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

// One thread: the item barriers; the caller fences the initialization.
template <class C> __device__ __forceinline__ void init_item_bars(const Smem<C> &sm) {
  for (int s = 0; s < C::kPanelSlots; ++s) {
    mbar_init(sm.bar(kBPanelFull + s), kProdThreads);
    mbar_init(sm.bar(kBPanelEmpty + s), 1);
  }
  for (int q = 0; q < 2; ++q) {
    mbar_init(sm.bar(kBQFull + q), kProdThreads);
    mbar_init(sm.bar(kBQEmpty + q), 1);
  }
  for (int b = 0; b < 2; ++b) {
    mbar_init(sm.bar(kBSFull + b), 1);
    mbar_init(sm.bar(kBSFree + b), 4);
    mbar_init(sm.bar(kBPFull + b), 4);
    mbar_init(sm.bar(kBOFull + b), 1);
    mbar_init(sm.bar(kBOFree + b), 4);
  }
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
  const float a = M == Mn ? 1.f : tc_exp2(__fsub_rn(M, Mn));
  const float b = lse == Mn ? 1.f : tc_exp2(__fsub_rn(lse, Mn));
  W = __fadd_rn(__fmul_rn(W, a), b);
  M = Mn;
  return MergeCoef{a, b};
}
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

// One segment slot per head: 192 BF16 values, then the FP32 log-sum-exp.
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
// over the 192 dims; records read at L2 (stored by other CTAs, after the caller's acquire of the
// unit's counter). The output is the token's O image (the head slots past the rank's heads
// included), then the group's barrier and one release arrival on kCntOImage.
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

// =====================================================================================================================
// Producer group (warps 8..10, pt = 0..95): claims items, plans their tiles, loads Q^T, gathers the
// panels.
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
                                              ProducerState<C> &ps, int pt, int cta) {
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
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const uint8_t *rec = a.arena_main + arena::k8_rec_off(tok, 2 * c16 + hh);
          uint64_t lo, hi;
          ld_rec_gpu(rec, lo, hi);
          while (uint32_t(hi >> 32) != a.epoch)
            ld_rec_gpu(rec, lo, hi);
          sts_64(panel + panel_off(e * kBlockRows + (pos & 15), c16) + 8u * uint32_t(hh),
                 make_uint2(uint32_t(lo), uint32_t(lo >> 32)));
        }
      }
    }
  }
  fence_proxy_async_smem();
  mbar_arrive(sm.bar(g.kind == 1 ? kBQFull + int(g.idx) : kBPanelFull + g.slot));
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
                                           int pt, int cta) {
  ps.pend[(ps.head + ps.npend) & 3] = g;
  ++ps.npend;
  if (ps.npend > keep) {
    cp_async_wait_n(keep);
    while (ps.npend > keep)
      signal_oldest(a, sm, ps, pt, cta);
  }
}
template <class C>
__device__ __forceinline__ void flush_pending(const ItemArgs &a, const Smem<C> &sm,
                                              ProducerState<C> &ps, int pt, int cta) {
  if (ps.npend == 0)
    return;
  cp_async_wait_0();
  while (ps.npend > 0)
    signal_oldest(a, sm, ps, pt, cta);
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
  int *fl = sm.flags(), *eb = sm.ent_blk();
  const uint8_t **ea = sm.ent_addr();
  if (pt < arena::kSelRecPerTok) {
    const uint8_t *p = a.arena_main + arena::selrec_off(tok, pt);
    uint64_t lo, hi;
    ld_rec(p, lo, hi);
    while (uint32_t(hi >> 32) != a.epoch) {
      __nanosleep(32);
      ld_rec(p, lo, hi);
    }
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
  for (int e = pt; e < padded; e += kProdThreads) {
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
    eb[e] = blk;
    ea[e] = blk >= 0 ? k_block(a, req, blk) : a.zero16;
  }
  named_sync(kBarProd, kProdThreads);
  return count;
}

template <class C>
__device__ void producer_loop(const ItemArgs &a, const Smem<C> &sm, int cta, int grid, int pt) {
  ProducerState<C> ps{};
  int *fl = sm.flags();
  // Groups kept unsignaled after a commit (tile j is signaled once tile j + keep is committed;
  // kItemGatherDepth = keep + 1 groups in flight). Committing tile t waits for the PV of tile t - S
  // (S panel slots). The issuer needs tile j signaled before PV(j), so keep <= S - 1 excludes the
  // cycle.
  constexpr int keep = tp7m_policy::kItemGatherDepth - 1;
  static_assert(keep >= 0 && keep <= C::kPanelSlots - 1, "gather depth: 1 .. panel slots");
  const int n_items = a.n_tokens * a.G;
  const uint32_t inc = uint32_t(max(n_items, grid));
  const uint32_t base = (a.use - 1u) * inc;
  int k = cta < n_items ? cta : -1;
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
        // Selection ACK: every selection read of this CTA precedes the arrival (the plans are in
        // shared memory, the producer barriers above); the last of the kGrid arrivals of the call
        // releases the records to rank0.
        if (pt == 0) {
          __threadfence();
          const uint32_t before = atomicAdd(a.panel_barrier, 1u);
          if (panel_barrier_last(before, a.epoch) && a.selection_ack != nullptr) {
            fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
            asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(a.selection_ack), "r"(a.epoch)
                         : "memory");
          }
        }
        break;
      }
    }
    const int unit = k / a.G, g = k - unit * a.G;
    const int req = unit / kTokPerReq, tokj = unit % kTokPerReq;
    const int past = a.past[req];
    flush_pending(a, sm, ps, pt, cta); // before blocking on the plan or a Q^T buffer
    // ---- plan: the segment's tile range ----
    const int nsel = plan_selection<C>(a, sm, unit, req, pt);
    const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
    const int tps = kTokTilesMax / a.G;
    const int t0 = min(g * tps, ntile_all);
    const int t1 = min((g + 1) * tps, ntile_all);
    if (t0 >= t1) {
      // empty segment (G > 1 only): an empty record, the arrival, and the merge when last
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
      k = -1;
      continue;
    }
    // ---- Q^T of the item ----
    const int qb = int(ps.qitem % uint32_t(C::kNQ));
    if (ps.qitem >= uint32_t(C::kNQ))
      mbar_wait(sm.bar(kBQEmpty + qb), ((ps.qitem / uint32_t(C::kNQ)) - 1u) & 1u);
    {
      const uint32_t qt = sm.qt_s(qb);
      // one Q8 record (8 dims) per (head, lane), polled for its arena's epoch
      for (int idx = pt; idx < kHeadsMax * 32; idx += kProdThreads) {
        const int h = idx >> 5, l = idx & 31;
        if (h < a.heads) {
          const bool tl = h >= kLayerMainHeads;
          const uint8_t *rec =
              (tl ? a.arena_tail : a.arena_main) +
              arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l);
          const uint32_t tag = tl ? a.tail_epoch : a.epoch;
          uint64_t lo, hi;
          ld_rec_gpu(rec, lo, hi);
          while (uint32_t(hi >> 32) != tag)
            ld_rec_gpu(rec, lo, hi);
          sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
                 make_uint2(uint32_t(lo), uint32_t(lo >> 32)));
        }
      }
      cp_async_commit(); // an empty group: the pending-group accounting is that of a tile
      push_group(a, sm, ps, PendingGroup{1, uint32_t(qb), 0, 0, 0, 0}, keep, pt, cta);
      ++ps.qitem;
    }
    // ---- tiles ----
    for (int ti = t0; ti < t1; ++ti) {
      const uint32_t j = ps.tile;
      const int slot = int(j % uint32_t(C::kPanelSlots));
      if (j >= uint32_t(C::kPanelSlots))
        mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
      TileInfo *info = sm.info(slot);
      if (pt < kTileBlocks) {
        info->blk[pt] = sm.ent_blk()[ti * kTileBlocks + pt];
      }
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
      // gather: chunk i = row R (= 16 e + r) x 16 + c16, rows beyond the block's history
      // zero-filled
      const uint32_t panel = sm.panel_s(slot);
      bool inject = false;
#pragma unroll
      for (int e = 0; e < kTileBlocks; ++e) {
        const int blk = info->blk[e];
        inject |= blk >= 0 && blk * kBlockRows + kBlockRows > past &&
                  blk * kBlockRows <= past + kTokPerReq - 1;
      }
      for (int i = pt; i < kTileKeys * 16; i += kProdThreads) {
        const int R = i >> 4, c16 = i & 15, e = R >> 4, r = R & 15;
        const int blk = info->blk[e];
        const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
        const bool live = r < hist;
        const uint8_t *rows = sm.ent_addr()[ti * kTileBlocks + e];
        const uint8_t *src = live ? rows + size_t(r) * kKDim + c16 * 16 : a.zero16;
        cp_async_16_zfill(panel + panel_off(R, c16), src, live ? 16u : 0u);
      }
      cp_async_commit();
      push_group(a, sm, ps, PendingGroup{2, j, slot, int(inject), req, past}, keep, pt, cta);
      ++ps.tile;
    }
    k = -1;
  }
  flush_pending(a, sm, ps, pt, cta);
  // end marker: one more slot, no gather
  {
    const uint32_t j = ps.tile;
    const int slot = int(j % uint32_t(C::kPanelSlots));
    if (j >= uint32_t(C::kPanelSlots))
      mbar_wait(sm.bar(kBPanelEmpty + slot), ((j / uint32_t(C::kPanelSlots)) - 1u) & 1u);
    if (pt == 0)
      sm.info(slot)->flags = kEnd;
    mbar_arrive(sm.bar(kBPanelFull + slot));
  }
}

// =====================================================================================================================
// MMA issuer (warp 11, lane 0).
// =====================================================================================================================
template <class C>
__device__ void issuer_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int cta) {
  constexpr uint32_t kIdQk = idesc_f8(128, C::kNCol, false, false);
  constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
  constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
  uint32_t qi = 0;
  // Waits for tile j's panel and issues its QK; returns false at the end marker.
  const auto issue_qk = [&](uint32_t j) -> bool {
    const int slot = int(j % uint32_t(C::kPanelSlots)), b = int(j % uint32_t(C::kNB));
    mbar_wait(sm.bar(kBPanelFull + slot), (j / uint32_t(C::kPanelSlots)) & 1u);
    const TileInfo &ti = *sm.info(slot);
    const int flags = ti.flags;
    if (flags & kEnd)
      return false;
    const int qb = ti.qb;
    if (flags & kFirst) {
      mbar_wait(sm.bar(kBQFull + qb), (qi / uint32_t(C::kNQ)) & 1u);
      ++qi;
    }
    if (j >= uint32_t(C::kNB))
      mbar_wait(sm.bar(kBSFree + b), ((j / uint32_t(C::kNB)) - 1u) & 1u); // S^T buffer read out
    tc_fence_after();
    const uint32_t panel = sm.panel_s(slot), qt = sm.qt_s(qb);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      mma_ss(tmem + C::tm_s(b), desc_k_panel(panel, k), desc_q(qt, C::kNCol, k), kIdQk, k > 0);
    tc_commit(sm.bar(kBSFull + b));
    if (flags & kLast)
      tc_commit(sm.bar(kBQEmpty + qb));
    return true;
  };
  const auto issue_pv = [&](uint32_t j) {
    const int slot = int(j % uint32_t(C::kPanelSlots)), b = int(j % uint32_t(C::kNB));
    mbar_wait(sm.bar(kBPFull + b),
              (j / uint32_t(C::kNB)) & 1u); // P^T written (S^T read, previous O^T read)
    tc_fence_after();
    const uint32_t panel = sm.panel_s(slot), pt = sm.pt_s(b);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_ss(tmem + C::tm_o128(b), desc_v_panel(panel, 1, k), desc_p(pt, k), kIdPv128, k > 0);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      mma_ss(tmem + C::tm_o64(b), desc_v_panel(panel, 3, k), desc_p(pt, k), kIdPv64, k > 0);
    tc_commit(sm.bar(kBOFull + b));
    tc_commit(sm.bar(kBPanelEmpty + slot));
  };
  for (uint32_t j = 0;; ++j) {
    if (!issue_qk(j))
      break;
    issue_pv(j);
  }
}

// =====================================================================================================================
// WG0: softmax (warps 0..3; lane = key 32 w + lane).
// =====================================================================================================================
template <class C>
__device__ void softmax_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp,
                             int lane, int cta) {
  const int key = warp * 32 + lane, e = key >> 4, r = key & 15;
  float *stm = sm.state_m(), *stw = sm.state_w();
  for (uint32_t j = 0;; ++j) {
    const int slot = int(j % uint32_t(C::kPanelSlots)), b = int(j % uint32_t(C::kNB));
    mbar_wait(sm.bar(kBPanelFull + slot), (j / uint32_t(C::kPanelSlots)) & 1u);
    const TileInfo &ti = *sm.info(slot);
    const int flags = ti.flags;
    if (j >= uint32_t(C::kNB))
      mbar_wait(sm.bar(kBOFree + b),
                ((j / uint32_t(C::kNB)) - 1u) & 1u); // buffer b of tile j - kNB merged
    if (flags & kEnd) {
      if (warp == 0 && lane == 0)
        sm.hdr(b)->flags = kEnd;
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(kBPFull + b));
      break;
    }
    const int past = ti.past, blk = ti.blk[e];
    const int pos = blk * kBlockRows + r;
    const bool key_ok = blk >= 0 && pos <= past + kTokPerReq - 1;
    mbar_wait(sm.bar(kBSFull + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    const uint32_t s_t = tmem_at(tmem + C::tm_s(b), warp, 0u);
    const uint32_t pt = sm.pt_s(b);
    for (int ch = 0; ch < C::kChunks; ++ch) {
      float s[32];
      tmem_ld_x32(s_t + uint32_t(32 * ch), s);
      tc_ld_wait();
      if (ch == C::kChunks - 1) {
        tc_fence_before();
        __syncwarp();
        if (lane == 0)
          mbar_arrive(sm.bar(kBSFree + b));
      }
      // valid columns of this key in the chunk
      uint32_t vbits = 0u;
      if (key_ok && pos <= past + ti.tok)
        vbits = a.heads >= 32 ? 0xffffffffu : ((1u << a.heads) - 1u);
      float x[32];
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s[i] = ((vbits >> i) & 1u) ? s[i] : -INFINITY;
        x[i] = s[i];
      }
      const float mpart = xreduce32<true>(x, lane);
      float *rmax = sm.red(0, ch & 1), *rsum = sm.red(1, ch & 1);
      rmax[warp * 32 + lane] = mpart;
      named_sync(kBarWg0, 128);
      const float m =
          fmaxf(fmaxf(rmax[lane], rmax[32 + lane]), fmaxf(rmax[64 + lane], rmax[96 + lane]));
      const float mc = m == -INFINITY ? -INFINITY : __fmul_rn(m, a.c);
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float mc0 = __shfl_sync(0xffffffffu, mc, i),
                    mc1 = __shfl_sync(0xffffffffu, mc, i + 1);
        x[i] = s[i] == -INFINITY ? 0.f : tc_exp2(__fsub_rn(__fmul_rn(s[i], a.c), mc0));
        x[i + 1] = s[i + 1] == -INFINITY ? 0.f : tc_exp2(__fsub_rn(__fmul_rn(s[i + 1], a.c), mc1));
        const uint32_t pair = e4m3x2_from_f32(x[i], x[i + 1]);
        if ((i & 2) == 0)
          w[i >> 2] = pair;
        else
          w[i >> 2] |= pair << 16;
      }
      const uint32_t prow = pt + uint32_t(ch) * 4096u;
      sts_128(prow + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
      sts_128(prow + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
      const float lpart = xreduce32<false>(x, lane);
      rsum[warp * 32 + lane] = lpart;
      named_sync(kBarWg0, 128);
      if (warp == 0) {
        const int col = 32 * ch + lane;
        const float l = __fadd_rn(
            __fadd_rn(__fadd_rn(rsum[lane], rsum[32 + lane]), rsum[64 + lane]), rsum[96 + lane]);
        const bool live = l >= 0.5f;
        const float inv = live ? __frcp_rn(l) : 0.f;
        const float lse = live ? __fadd_rn(mc, log2f(l)) : -INFINITY;
        float M = (flags & kFirst) ? -INFINITY : stm[col], W = (flags & kFirst) ? 0.f : stw[col];
        const MergeCoef cf = merge_step(M, W, lse);
        stm[col] = M;
        stw[col] = W;
        sm.coef(b)[col] = make_float4(inv, cf.a, cf.b, W);
        if (flags & kLast)
          sm.lse(b)[col] = merged_lse(M, W);
      }
    }
    fence_proxy_async_smem(); // this thread's P^T rows before the PV MMAs
    if (warp == 0 && lane == 0) {
      ItemHdr *hd = sm.hdr(b);
      hd->flags = flags;
      hd->unit = ti.unit;
      hd->g = ti.g;
      hd->req = ti.req;
      hd->tok = ti.tok;
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBPFull + b));
  }
}

// =====================================================================================================================
// WG1: merge (warps 4..7; quarter q = warp - 4; dims 32 q + lane (M128) and 128 + 16 q + lane, lane
// < 16 (M64)).
// =====================================================================================================================
template <class C>
__device__ void merge_loop(const ItemArgs &a, const Smem<C> &sm, uint32_t tmem, int warp, int lane,
                           int cta) {
  const int q = warp - 4;
  const int d128 = 32 * q + lane, d64 = 128 + 16 * q + lane;
  int *fl = sm.flags();
  for (uint32_t j = 0;; ++j) {
    const int b = int(j % uint32_t(C::kNB));
    mbar_wait(sm.bar(kBPFull + b), (j / uint32_t(C::kNB)) & 1u);
    const ItemHdr hd = *sm.hdr(b);
    if (hd.flags & kEnd)
      break;
    const bool first = (hd.flags & kFirst) != 0, last = (hd.flags & kLast) != 0;
    mbar_wait(sm.bar(kBOFull + b), (j / uint32_t(C::kNB)) & 1u);
    tc_fence_after();
    const float4 *cf = sm.coef(b);
    const uint32_t o128 = tmem_at(tmem + C::tm_o128(b), q, 0u),
                   o64 = tmem_at(tmem + C::tm_o64(b), q, 0u);
    const uint32_t acc128 = tmem_at(tmem + C::kTmAcc128, q, 0u),
                   acc64 = tmem_at(tmem + C::kTmAcc64, q, 0u);
    for (int c0 = 0; c0 < C::kNCol; c0 += 16) {
      float pv[16], ac[16], pv64[16], ac64[16];
      tmem_ld_x16(o128 + uint32_t(c0), pv);
      tmem_ld_x16(o64 + uint32_t(c0), pv64);
      if (!first) {
        tmem_ld_x16(acc128 + uint32_t(c0), ac);
        tmem_ld_x16(acc64 + uint32_t(c0), ac64);
      }
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float4 k = cf[c0 + i];
        const float os = __fmul_rn(pv[i], k.x);
        ac[i] = fmaf(k.z, os, first ? 0.f : __fmul_rn(ac[i], k.y));
        const float os64 = __fmul_rn(pv64[i], k.x);
        ac64[i] = fmaf(k.z, os64, first ? 0.f : __fmul_rn(ac64[i], k.y));
      }
      if (!last) {
        tmem_st_x16(acc128 + uint32_t(c0), ac);
        tmem_st_x16(acc64 + uint32_t(c0), ac64);
      } else {
        // the item's result: segment record g (G = 1 included)
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int col = c0 + i;
          if (!col_valid<C>(col, a.heads))
            continue;
          const float W = cf[col].w;
          uint16_t *dst = seg_o_at<C>(a, hd.unit, hd.g, col);
          dst[d128] = f32_to_bf16_bits(merged_value(ac[i], W));
          if (lane < 16)
            dst[d64] = f32_to_bf16_bits(merged_value(ac64[i], W));
        }
      }
    }
    if (last && q == 0) {
      for (int col = lane; col < C::kNCol; col += 32) {
        if (!col_valid<C>(col, a.heads))
          continue;
        *seg_lse_at<C>(a, hd.unit, hd.g, col) = sm.lse(b)[col];
      }
    }
    if (!last)
      tc_st_wait();
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(sm.bar(kBOFree + b));
    if (last) {
      named_sync(kBarWg1, 128); // every WG1 thread stored its part of the record
      if (q == 0 && lane == 0) {
        __threadfence();
        const uint32_t old = atom_add_acq_rel_gpu(a.seg_cnt + hd.unit, 1u);
        fl[2] = old == uint32_t(a.G) * a.use - 1u;
      }
      named_sync(kBarWg1, 128);
      if (fl[2])
        merge_segments<C>(a, hd.unit, q, 4, lane, kBarWg1, 128);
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
  const Smem<C> sm{smem, ring};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < 4)
    softmax_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 8)
    merge_loop<C>(a, sm, tmem, warp, lane, cta);
  else if (warp < 11)
    producer_loop<C>(a, sm, cta, grid, tid - 256);
  else if (lane == 0)
    issuer_loop<C>(a, sm, tmem, cta);
  __syncwarp();
}
// One thread before the phase: the barriers; every thread: the Q^T padding rows (zero), then a CTA
// barrier by the caller.
template <class C> __device__ void item_setup(uint8_t *smem, int tid) {
  const Smem<C> sm{smem, nullptr};
  if (tid == 0)
    init_item_bars(sm);
  // every row of every Q^T buffer zero: the item loads overwrite the valid rows, the padding rows
  // stay zero
  for (int q = 0; q < C::kNQ; ++q) {
    uint8_t *qt = smem + C::kQtOff + uint32_t(q) * C::kQtBytes;
    for (int idx = tid; idx < C::kNCol * 16; idx += kBlock) {
      const int row = idx >> 4, c16 = idx & 15;
      *reinterpret_cast<uint4 *>(qt + qt_off(row, C::kNCol, c16)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0)
    mbar_fence_init();
  fence_proxy_async_smem();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
