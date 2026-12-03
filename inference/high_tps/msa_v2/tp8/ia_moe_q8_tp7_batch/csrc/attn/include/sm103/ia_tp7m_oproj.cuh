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
//
// Units (ia_tp7m_oproj_plan.h): (grp, tile, kh), one 128-token pass of 8 (kh = 0, pages 0..7: a
// 64-K32-step chain) or 7 (kh = 1, pages 8..14: 56 K32 steps) pages, at every N; a CTA runs its
// units in the canonical order (deadlock freedom).
//   producer warps: per unit the first min(4, pages) A pages ahead of the gate (weights only),
//     then the pass; ptid 32 gates the B stages on kCntOImage word grp >= tokens of the group x
//     use, followed by the operand fence (generic stores of other CTAs -> bulk copies);
//   kh = 1, consumers: the pass with the register epilogue, the FP32 result stored into the panel
//     buffer (MegaArgs::panel_partial, [kNCap][kH] FP32) at [token][128 tile + row]; a consumer
//     barrier, then one red.release.gpu on kCntOprojPair word grp;
//   kh = 0, consumers: the pass with the staged epilogue; its pre-rounding hook waits (once per
//     thread, lazily: the MMAs of the unit run first) for kCntOprojPair word grp >= 56 x use and
//     adds the K-half-1 partial, v = RN(acc_kh0 + part_kh1), before the bf16 rounding; the record
//     hook forms the RS records of the tile's owner (owner tile / 7, chunks 2 (tile % 7) and
//     2 (tile % 7) + 1).
// RS record (the single-request package's format, read by every owner's OWNER, rank0's in the
// index kernel): owner o's main IA arena at arena::inbox1_off(epoch, src = rank, chunk,
// token, rec), rec < 11: words 0..2 = rows 6 rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs
// (the lower row in the low half; rec 10: rows 60..63, word 2 = 0), word 3 = the slot epoch;
// st.relaxed.sys 16-B single-copy stores (the tag validates the data).
//
// Pair buffer reuse: each (grp, tile) slice is written once per call by its kh = 1 unit and read
// once by its kh = 0 unit after the pair line, so a call has no WAR on it; the next call on the
// slot runs pool >= 3 layers later (ia_m3_abi.h "Launch order"). The pair line and the O-image
// gate are monotonic counters of the call's set B (targets = per-call arrivals x use count).
//
// Caller (phase_oproj): the unit engine's state (Producer / Consumer ring items, UnitBState /
// UnitCState, the Bars) continues from the PROJ phase of the CTA. The B stages and the bf16 staging
// lie in the op scratch and the tensor memory columns [0, 304) are used: both must be free at the
// CTA's first B stage and first MMA (the phase before OPROJ ends with a CTA barrier).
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
  uint8_t *arena;           // this rank's main IA arena of the slot: counter set B, the O image
  uint8_t *const *owners;   // the eight ranks' main IA arenas (MegaArgs::result_peers): inbox1
  const uint8_t *wo_pages;  // MegaArgs::wo_unit_pages: 56 tiles x 15 unit pages
  float *panel;             // MegaArgs::panel_partial: the pair buffer [kNCap][kH] FP32
  int rank;                 // the RS records' source (1..7)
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
// One warp (all lanes): every lane acquires a monotonic counter word once it reached target; lane
// 0 polls with a back-off, then each lane's acquire load (normally its first) observes it.
__device__ __forceinline__ void warp_wait_counter(const uint32_t *word, uint32_t target, int lane) {
  if (lane == 0)
    while (!counter_reached(ld_relaxed_gpu(word), target))
      __nanosleep(32);
  __syncwarp();
  while (!counter_reached(ld_acquire_gpu(word), target)) {
  }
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
// A pages issued ahead of a unit's pass (the ring depth or the unit's pages).
__device__ __forceinline__ int unit_prefetch(const OprojUnit &u) {
  const int np = unit_pages(u).npages;
  return np < kRingSlots ? np : kRingSlots;
}

// ---- producer side (all four producer warps) ----
// One unit: its first unit_prefetch A pages, then the pass (ptid 32 gates the B stages on the
// group's O-image word).
__device__ __forceinline__ void produce_unit(const OprojArgs &a, Producer &prod, un::UnitBState &bs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             const OprojUnit &u) {
  const ug::UnitPages up = unit_pages(u);
  const uint8_t *pages = unit_a_pages(a, u);
  const int pf = unit_prefetch(u);
  un::produce_a(prod, pages, 0, pf);
  const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
  const uint32_t target = counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use);
  auto gate = [&]() {
    while (!counter_reached(ld_relaxed_gpu(word), target))
      __nanosleep(32);
    un::operand_fence();
  };
  un::produce_pass(prod, bs, bars, bstage_s, pages, up.npages, pf, unit_b_image(a, u), gate);
}
// The CTA's units in the canonical order.
__device__ __forceinline__ void oproj_produce(const OprojArgs &a, Producer &prod,
                                              un::UnitBState &bs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, int cta) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p))
    produce_unit(a, prod, bs, bars, bstage_s, unit_at_position(p));
}
// ---- consumer side (all 256 consumer threads) ----
// kh = 0 pre-rounding hook: the pair wait (once per thread), then v += the K-half-1 partial.
struct PairAdd {
  const float *slice; // the (grp, tile) slice: [token of the group][kH] at row 128 tile
  const uint32_t *word;
  uint32_t target;
  bool ready;
  __device__ __forceinline__ void operator()(int row, int tok0, int n, float (&v)[32]) {
    if (!ready) {
      warp_wait_counter(word, target, int(threadIdx.x) & 31);
      ready = true;
    }
    un::PreAddF32{slice, kH}(row, tok0, n, v);
  }
};
// kh = 0 record hook: the RS records of one 64-token group of the pass from the bf16 staging
// image [token][128 rows] (token t at + 256 t, row r at + 2 r); lane q < 22 of warp w stores
// record q (chunk chunk0 + q / 11, rec q % 11) of tokens w, w + 8, ... (a token's 22 records are
// 352 contiguous bytes of the owner's inbox).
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

// One unit.
__device__ __forceinline__ void consume_unit(const OprojArgs &a, Consumer &cons, un::UnitCState &cs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             uint32_t staging_s, uint32_t tmem, const OprojUnit &u,
                                             int tid, int lane, int warp) {
  const int npages = unit_pages(u).npages, tok0 = group_tok0(u.grp);
  const int ntok = group_tokens(a.n_tokens, u.grp);
  float *slice = a.panel + size_t(tok0) * kH + size_t(u.tile) * un::kTile;
  uint32_t *word = pair_word(a.arena, a.n_requests, u.grp);
  if (u.kh == 1) {
    const un::EpiStoreF32 st{slice, kH};
    un::consume_pass(cons, cs, bars, bstage_s, tmem, npages, ntok, st, lane, warp);
    // every consumer thread's slice stores (and its loads of the accumulator) precede the release
    consumer_sync();
    if (tid == 0)
      red_release_gpu_add(word, 1u);
  } else {
    PairAdd pre{slice, word, counter_target(pair_group_arrivals(), a.use), false};
    const RsRecords rec{a.owners[tile_owner(u.tile)], a.rank, a.epoch, tok0, tile_chunk0(u.tile)};
    un::consume_pass_staged_pre(cons, cs, bars, bstage_s, tmem, npages, ntok, staging_s, pre, rec,
                                tid, lane, warp);
  }
}
// The CTA's units in the canonical order (the producers' order). The CTA's last unit ends with a
// consumer barrier after every TMEM load and staging read of the phase (kh = 1: the release
// barrier; kh = 0: the staged epilogue's), so the caller may reuse the op scratch and the tensor
// memory columns once this returns.
__device__ __forceinline__ void oproj_consume(const OprojArgs &a, Consumer &cons,
                                              un::UnitCState &cs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, uint32_t staging_s, uint32_t tmem,
                                              int cta, int tid, int lane, int warp) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p))
    consume_unit(a, cons, cs, bars, bstage_s, staging_s, tmem, unit_at_position(p), tid, lane,
                 warp);
}

} // namespace tp7m_oproj
} // namespace m3ia
