#pragma once
// Output projection (OPROJ) of the multi-request TP7 attention (ranks 1..7): the tcgen05 units of
// ia_attn_unit.cuh over the call's O image, K split 2 with the pair protocol, and the
// reduce-scatter (RS) records of every token's 7168 output rows into the owners' inboxes.
//
// Operands. A = Wo as unit pages (MegaArgs::wo_unit_pages: 56 tiles x 15 pages over the O image's
// K order, ia_unit_layout.h): pages 0..11 the 16 main heads (K = 3072), pages 12..14 the
// kTailMaxHeads tail head slots, whose columns beyond the rank's active tail heads are zero codes
// (the host packs them so). B = the O image (arena::kOImg / kOImgSf of this rank's main IA arena),
// written by the attention items: one arrival per token on kCntOImage word grp once the token's
// image (all 20 head slots, the inactive tail slots as zero codes with scale 127) is stored.
// Units (ia_tp7m_oproj_plan.h): (grp, tile, kh); a CTA runs its units in the canonical order
// (deadlock freedom). K partition of a tile's 15 pages (256 K, 8 K32 steps per page), each unit's
// pages chained into one FP32 TMEM accumulator (no promotion), the whole-range kernel's at every N
// (unit_pages, ug::wo_unit): kh = 0 pages 0..7, 64 K32 steps; kh = 1 pages 8..14, 56 K32 steps;
//   N = 152 .. 256  one pass per unit over its token group grp (128 tokens, then N - 128);
//   N = 136 / 144   one unit per (tile, kh) over all N tokens (both groups; oproj_opb_w: the same
//                   K pages for the A pages and the B image);
//   at every N the tile's value is RN(acc_kh0 + acc_kh1), one FP32 add of the two accumulators
//   (the pair epilogue below; at N = 136 / 144 for tokens >= kWideSplit by the kh = 1 unit), then
//   one rounding to bf16 (the RS records).
// Every unit runs on the opb pipeline (ia_tp7m_oproj_phase.cuh: oproj_opb, N > kWRows;
// oproj_opb_w, the wide calls, one unit per (tile, kh) with the split pair epilogue):
//   B stages: gated on kCntOImage word grp >= tokens of the group x use, followed by the operand
//     fence (generic stores of other CTAs -> bulk copies);
//   kh = 1: the K-half-1 FP32 accumulator stored into the panel buffer (MegaArgs::panel_partial,
//     [kNCap][kH] FP32: element (token, 128 tile + row), un::EpiStoreF32); a consumer barrier,
//     then the tile's pair tag (pair_tag_rec below) and one arrival on kCntOprojPair word grp;
//   kh = 0: after its partner's pair tag, the K-half-1 partial added in FP32, v = RN(acc_kh0 +
//     part_kh1), before the one bf16 rounding (staged_epilogue_pair_pre / _post); the record hook
//     forms the RS records of the tile's owner (owner tile / 7, chunks 2 (tile % 7) and 2 (tile %
//     7) + 1).
// RS record (the single-request package's format, read by every owner's OWNER, rank0's in the
// index kernel): owner o's main IA arena at arena::inbox1_off(epoch, src = rank, chunk,
// token, rec), rec < 11: words 0..2 = rows 6 rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs
// (the lower row in the low half; rec 10: rows 60..63, word 2 = 0), word 3 = the slot epoch;
// st.relaxed.sys 16-B single-copy stores (the tag validates the data).
// Pair buffer reuse: each (grp, tile) slice is written once per call by its kh = 1 unit and read
// once by its kh = 0 unit after the tile's pair tag (the wide calls also: the kh = 0 unit's FP32
// values of tokens >= kWideSplit and the tile's split record, read once by the kh = 1 unit after
// that record, below), so a call has no WAR on it; the next call on the slot runs pool >= 3 layers
// later (ia_m3_abi.h "Launch order"). The pair line and the O-image gate are monotonic counters of
// the call's set B (targets = per-call arrivals x use count).
#include "ia_attn_unit.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_oproj {

namespace un = attn::unit;
namespace ug = unit_geom;

static_assert(kCntOImage == 58 && kCntOprojPair == 59 &&
                  oproj_pair_arrivals() == pair_group_arrivals() &&
                  o_image_arrivals(kGroupTokens) == uint32_t(kGroupTokens) &&
                  kMaxGroups <= kCounterLineWords && kGroupTokens >= kMinGroupTokens,
              "the O-image gate and pair lines of the ABI's counter registry, one word per group");
static_assert(kOwnerChunks == m3ia::kOwnerChunks && kOwnerRows == kTilesPerOwner * un::kTile &&
                  kAttnRsRecPerTok == 11 && kAttnRsRecElems == 6 &&
                  kAttnRsRecElems * (kAttnRsRecPerTok - 1) < 64 &&
                  kAttnRsRecElems * kAttnRsRecPerTok >= 64,
              "RS records: 11 six-row records per 64-row chunk, two chunks per Wo tile");
static_assert(arena::kOImgPages == ug::kWoPages && arena::kOImgKBlocks == 2 * ug::kWoPages &&
                  ug::kWoHalfPages0 + ug::kWoHalfPages1 == arena::kOImgPages && kH == ug::kHidden,
              "the O image's 15 pages are the K of the Wo unit table");

struct OprojArgs {
  uint8_t *arena;          // this rank's main IA arena of the slot: counter set B, the O image
  uint8_t *const *owners;  // the eight ranks' main IA arenas (MegaArgs::result_peers): inbox1
  const uint8_t *wo_pages; // MegaArgs::wo_unit_pages: 56 tiles x 15 unit pages
  float *panel; // MegaArgs::panel_partial: the pair buffer [kNCap][kH] FP32 slots (token, 128
                // tile + row): the kh = 1 FP32 partials; the wide calls' kh = 0 FP32 accumulators
                // of tokens >= kWideSplit; the split and pair records (row kNCap - 1, below)
  int rank;     // the RS records' source (1..7)
  int n_tokens, n_requests; // the call's shape (the request table)
  uint32_t epoch;           // the slot epoch after the entry advance: record tags, inbox bank
  uint32_t use;             // the use count of set B after the entry advance: counter targets
};
// am: the main panel's arguments (a __grid_constant__ parameter, so that owners points into the
// parameter space).
__device__ __forceinline__ OprojArgs oproj_args(const MegaArgs &am, int n_tokens, int n_requests,
                                                uint32_t epoch, uint32_t use) {
  return OprojArgs{am.peers[am.rank], am.result_peers, am.wo_unit_pages,
                   am.panel_partial,  am.rank,         n_tokens,
                   n_requests,        epoch,           use};
}

__device__ __forceinline__ uint32_t *o_image_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOImage).word + grp;
}
__device__ __forceinline__ uint32_t *pair_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOprojPair).word + grp;
}

// The unit's weight pages and its pass over the O image.
__device__ __forceinline__ ug::UnitPages unit_pages(const OprojUnit &u) {
  return ug::wo_unit(kKHalves * u.tile + u.kh);
}
__device__ __forceinline__ const uint8_t *unit_a_pages(const OprojArgs &a, const OprojUnit &u) {
  const ug::UnitPages up = unit_pages(u);
  return a.wo_pages + ug::table_page_off(up.tile, up.page0, ug::kWoPages);
}
__device__ __forceinline__ un::BImage unit_b_image(const OprojArgs &a, const OprojUnit &u) {
  return un::BImage{
      a.arena + arena::kOImg, a.arena + arena::kOImgSf, kNCap,
      unit_pages(u).page0,    group_tok0(u.grp),        group_tokens(a.n_tokens, u.grp)};
}

// ---- consumer side (all 256 consumer threads) ----
// kh = 0 record hook: the RS records of one 64-token group of the pass from the bf16 staging image
// [token][128 rows] (token t at + 256 t, row r at + 2 r); lane q < 22 of warp w stores record q
// (chunk chunk0 + q / 11, rec q % 11) of tokens w, w + 8, ... (a token's 22 records are 352
// contiguous bytes of the owner's inbox). The wide calls' split pair epilogue
// (ia_tp7m_oproj_phase.cuh oproj_opb_w): tokens below kWideSplit get their RS records from the kh =
// 0 unit, the others from the kh = 1 unit of the same tile, which reads the kh = 0 unit's FP32
// accumulator after that unit's split record: one self-validating 16-B record per tile (words:
// tile, rec_tag_nan(epoch), kWideSplitMagic, epoch = the call's slot epoch) at the pair buffer's
// last token row (kNCap - 1: no call of this segment uses it, N <= 256), written by the kh = 0 unit
// after its FP32 stores (consumer barrier, fence.release.gpu, one st.relaxed.gpu.b128), polled by
// every lane of the kh = 1 unit (ld.relaxed.gpu.b128 until every word matches, then
// fence.acquire.gpu). No counter word: the record is valid only for the call of its epoch, whatever
// other calls (other libraries, other request counts) did on the slot in between. 96: the kh = 0
// unit, whose eight pages (against the kh = 1 unit's seven) make its MMAs end last, hands the kh =
// 1 unit the FP32 values of the N - 96 = 40 / 48 last tokens only, and itself sends the records of
// tokens 0 .. 95, which keeps the hand-off short on the kh = 1 unit's path.
constexpr int kWideSplit = 96;
constexpr uint32_t kWideSplitMagic = 0x5a175a17u;
__device__ __forceinline__ uint8_t *wide_split_rec(float *panel, int tile) {
  return reinterpret_cast<uint8_t *>(panel + size_t(kNCap - 1) * size_t(kH)) + 16u * uint32_t(tile);
}
static_assert(kWideSplit % 32 == 0 && kWideSplit < un::kNPass && un::kWRows < kNCap - 1 &&
                  tp7m_policy::kNMax < kNCap - 1 && kTiles * 16 <= kH * 4 &&
                  (size_t(kNCap - 1) * kH * 4) % 16 == 0,
              "the wide split: whole 32-token chunks (staged from the split point, "
              "staged_epilogue_pair_hi); the split records in an unused token row");
// Per-tile pair records in the same unused token row (kNCap - 1), after the 56 split records: the
// pair tag of (grp, tile), written by the tile's kh = 1 unit of group grp after its FP32 partial
// stores (consumer barrier, then fence.release.gpu and one st.relaxed.gpu.b128 of {tile + 256 grp,
// rec_tag_nan(epoch), kPairTagMagic, epoch}), polled by every lane of the kh = 0 unit of the same
// (grp, tile) (ld.relaxed.gpu.b128 until every word matches, then fence.acquire.gpu); no reader
// waits the group's pair word, whose 56 arrivals per group the kh = 1 units make as well (the
// counter model). Valid only for the call of its epoch (the slot's pair buffer).
constexpr uint32_t kPairTagMagic = 0x7a9e7a9eu;
__device__ __forceinline__ uint8_t *pair_tag_rec(float *panel, int grp, int tile) {
  return reinterpret_cast<uint8_t *>(panel + size_t(kNCap - 1) * size_t(kH)) +
         16u * uint32_t(kTiles * (1 + grp) + tile);
}
static_assert(kTiles * (1 + kMaxGroups) * 16 <= kH * 4, "the pair tags fit the unused token row");
// Word 1 of the pair / split records: the epoch's complement with its top ten bits forced to one (=
// ~epoch while epoch < 2^22), so the word is a NaN as an FP32 value (exponent 0xFF, mantissa != 0)
// and its upper half a NaN as a BF16 value (0xFFC0 .. 0xFFFF): no finite FP32 or BF16 payload that
// other formats (other instances' FP32 pair partials, any BF16 slice) write into this token row can
// equal it, for every epoch; word 3 carries the whole epoch (a record of another call never
// matches).
__device__ __forceinline__ uint32_t rec_tag_nan(uint32_t epoch) { return ~epoch | 0xffc00000u; }
// The pair records' two sides. Publish: after a consumer barrier that follows every consumer
// thread's stores (the caller's), one thread: fence.release.gpu, then the record. Wait: every lane
// polls until all four words match (the call's epoch, the check words), then its fence.acquire.gpu.
__device__ __forceinline__ void pair_rec_publish(uint8_t *rec, uint32_t w0, uint32_t magic,
                                                 uint32_t epoch) {
  fence_release_gpu();
  st_rec_gpu(rec, w0, rec_tag_nan(epoch), magic, epoch);
}
// every lane of the waiting unit re-polls every 32 ns
__device__ __forceinline__ void pair_rec_wait(const uint8_t *rec, uint32_t w0, uint32_t magic,
                                              uint32_t epoch) {
  uint64_t lo, hi;
  ld_rec_gpu(rec, lo, hi);
  while (uint32_t(hi >> 32) != epoch || uint32_t(lo) != w0 ||
         uint32_t(lo >> 32) != rec_tag_nan(epoch) || uint32_t(hi) != magic) {
    __nanosleep(32);
    ld_rec_gpu(rec, lo, hi);
  }
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
// pair_rec_wait whose first poll (lo, hi: the record's ld_rec_gpu) the caller issued earlier:
// validated here, then the same polls (32 ns), the same all-four-words test and the same
// fence.acquire.gpu
__device__ __forceinline__ void pair_rec_wait_pre(const uint8_t *rec, uint32_t w0, uint32_t magic,
                                                  uint32_t epoch, uint64_t lo, uint64_t hi) {
  while (uint32_t(hi >> 32) != epoch || uint32_t(lo) != w0 ||
         uint32_t(lo >> 32) != rec_tag_nan(epoch) || uint32_t(hi) != magic) {
    __nanosleep(32);
    ld_rec_gpu(rec, lo, hi);
  }
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
struct RsRecords {
  uint8_t *inbox; // the owner's main IA arena
  int rank;
  uint32_t epoch;
  int tok_base; // the pass's first token
  int chunk0;   // the tile's first 64-row chunk of the owner's rows
  __device__ __forceinline__ void operator()(int tok0, int n, uint32_t staging_s, int tid) const {
    constexpr int kPerTok = 2 * kAttnRsRecPerTok;
    constexpr uint32_t kTokStaging = uint32_t(un::kTile) * 2u;
    static_assert(kPerTok <= 32, "a token's records are one warp instruction");
    uint8_t *base = inbox + arena::inbox1_off(epoch, rank, chunk0, tok_base + tok0, 0);
    const int q = tid & 31;
    if (q < kPerTok) {
      const int c = q / kAttnRsRecPerTok, rec = q - c * kAttnRsRecPerTok;
      const uint32_t qoff = uint32_t(64 * c + kAttnRsRecElems * rec) * 2u;
#pragma unroll 1
      for (int t = tid >> 5; t < n; t += kConsumerWarps) {
        const uint32_t src = staging_s + uint32_t(t) * kTokStaging + qoff;
        const uint32_t w0 = lds_u32(src), w1 = lds_u32(src + 4u);
        const uint32_t w2 = rec + 1 < kAttnRsRecPerTok ? lds_u32(src + 8u) : 0u;
        st_rec(base + size_t(t) * arena::kInbox1Tok + size_t(q) * 16, w0, w1, w2, epoch);
      }
    }
  }
};
static_assert(arena::inbox1_off(0u, 1, 3, 0, 0) + size_t(kAttnRsRecPerTok) * 16 ==
                      arena::inbox1_off(0u, 1, 4, 0, 0) &&
                  arena::inbox1_off(0u, 1, 2, 1, 0) - arena::inbox1_off(0u, 1, 2, 0, 0) ==
                      arena::kInbox1Tok,
              "a tile's two chunks are 22 consecutive records of a token; tokens kInbox1Tok apart");

// ---- wide calls (N = 136 / 144, un::wide_call): one unit per (tile, kh) over all N tokens ----
// The call's two token groups (128 + 8 / 16 tokens) complete in the same item round, so each (tile,
// kh) runs ONE wide unit over both: unit (tile, kh) on CTA 2 tile + kh (CTAs 0..111, one unit each;
// wide_unit_of). The layer kernel runs these units on the opb pipeline (ia_tp7m_oproj_phase.cuh
// oproj_opb_w: the gate on both groups' O-image words; the K halves of unit_pages for the A pages
// and the B image alike; the split pair epilogue: the kh = 1 unit stores its FP32 values of
// tokens 0 .. kWideSplit - 1 and its pair tag, then, after its partner's split record, writes the
// RS records of tokens kWideSplit .. N - 1; the kh = 0 unit stores its FP32 values of those tokens
// and the split record before its pair-tag wait (its kh = 1 partner's pair tag); each unit
// publishes before its only pair / split wait, one unit per CTA: live).
__device__ __forceinline__ bool wide_unit_of(int n, int cta, OprojUnit &u) {
  if (!un::wide_call(n) || cta >= kUnitsPerGroup)
    return false;
  u = OprojUnit{0, cta / kKHalves, cta % kKHalves};
  return true;
}
// Wide calls with item-less CTAs (N G < kGrid): one thread of item-less CTA i (< nidle) issues an
// L2 prefetch of the Wo pages that the wide units (tile, kh) with (2 tile + kh) % nidle == i stream
// after their gate (pages 3 .. npages - 1; the first three enter the unit CTA's opb A slots at the
// end of ITEM, ia_tp7m_oproj_phase.cuh). Weights only (layer constants of this call's OPROJ); a
// prefetch writes no memory and no shared state.
__device__ __forceinline__ void oproj_rest_l2_prefetch_w(const OprojArgs &a, int idle, int nidle) {
#pragma unroll 1
  for (int w = idle; w < kUnitsPerGroup; w += nidle) {
    const OprojUnit u{0, w / kKHalves, w % kKHalves};
    const uint8_t *pages = unit_a_pages(a, u);
    const int np = unit_pages(u).npages;
#pragma unroll 1
    for (int p = (np < 3 ? np : 3); p < np;
         ++p) // the opb pipeline's three first pages enter its A slots
      prefetch_l2_bulk(pages + size_t(p) * ug::kPageBytes, ug::kPageBytes);
  }
}
} // namespace tp7m_oproj
} // namespace m3ia
