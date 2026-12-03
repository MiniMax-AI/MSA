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
// Units (ia_tp7m_oproj_plan.h): (grp, tile, kh), one 128-token pass of oproj_kh0_pages(tile, rank)
// pages (kh = 0: 9 for an even tile, 10 for an odd one, 11 for long-split tiles; pages 0 .. kh0
// - 1) or of the rest (kh = 1: 6 / 5 / 4 pages) (unit_pages below: the kh = 1 slice and its pair
// arrival are ready by the time the kh = 0 unit's own MMAs end); a CTA runs its units in the
// canonical order (deadlock freedom).
//   producer warps: per unit the first min(4, pages) A pages ahead of the gate (weights only),
//     then the pass; producer warp 0 (ptid 0..31, converged; one elected lane issues the copies)
//     gates the B stages on kCntOImage word grp >= tokens of the group x use, followed by the
//     operand fence (generic stores of other CTAs -> bulk copies), and fills them;
//   kh = 1, consumers: the pass with the register epilogue, the FP32 result stored into the panel
//     buffer (MegaArgs::panel_partial) as the (grp, tile) slice [token][128 rows] (pair_slice
//     below: contiguous per tile; a token's 128 rows, one 128-B line per warp store); a consumer
//     barrier, then thread 0's release of the tile's ready flag (a 16-B record of the call's
//     epoch on its own line, pair_flag / pair_flag_publish below) and one red.release.gpu on
//     kCntOprojPair word grp (the ABI's per-call arrival; no thread of this instance waits on that
//     line);
//   kh = 0, consumers: the pass with the staged epilogue (consume_kh0: consumer warp 6 waits for
//     its tile's ready flag during the unit's MMAs and bulk-copies the tile's K-half-1 slice into
//     the ring slots of pages npages - 4 and npages - 3 (5 and 6 of an even tile's 9, 6 and 7 of an
//     odd tile's 10, 7 and 8 of a long-split tile's 11), once slot_bar shows them retired); every
//     thread adds its two chains and then the staged FP32 partial, v = RN(RN(acc_kh0 + accx_kh0)
//     + part_kh1) (pages 0 .. 7 and 8 .. npages - 1 of the unit: no chain over 64 K32 steps),
//     before the bf16 rounding;
//     the record hook forms the RS records of the tile's owner (owner 1 + tile / 8, chunks
//     2 (tile % 8) and 2 (tile % 8) + 1: the owner geometry of the instance, ia_tp7m_oproj_plan.h
//     Owners).
// RS record (the single-request package's format, read by every owner's OWNER): owner o's main IA
// arena at Owners::inbox1_off(epoch, src = rank, chunk, token, rec), rec < 11: words 0..2 = rows 6
// rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs (the lower row in the low half; rec 10: rows
// 60..63, word 2 = 0), word 3 = the slot epoch; 16-B single-copy stores, st.relaxed.sys
// (st.relaxed.gpu into this rank's own inbox: RsRecords::local) (the tag validates the data).
// Pair buffer reuse: each (grp, tile) slice is written once per call by its kh = 1 unit and read
// once by its kh = 0 unit after its tile's ready flag, so a call has no WAR on it; the next call on
// the slot runs pool >= 3 layers later (ia_m3_abi.h "Launch order"). The pair line and the O-image
// gate are monotonic counters of the call's set B (targets = per-call arrivals x use count).
// Caller (phase_oproj): the unit engine's state (Producer / Consumer ring items, UnitBState /
// UnitCState, the Bars) continues from the PROJ phase of the CTA. The B stages and the bf16 staging
// lie in the op scratch and the tensor memory columns [0, 320) are used (two alternating
// accumulators [0, 256), the SFA banks [256, 288) and the four SFB banks [288, 320)), and the
// second chain's accumulator kTmemAccX [384, 512) (OPROJ kh = 0 units): all must be free at the
// CTA's first B stage and first MMA (the phase before OPROJ ends with a CTA barrier).
#include "ia_attn_unit.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_oproj {

namespace un = attn::unit;
namespace ug = unit_geom;

// The unit engine's in-pass refills do not wait for the retire lane (ia_attn_unit.cuh
// produce_pass); its back-pressure is the wait on the slot's ring empty phase of item - 4 by the
// MMA lane before the page's commit and by the scale warps before the page's sfa arrival
// (pass_mainloop). The page counts per pass below. The K split point of the pair: kh = 0 takes
// pages 0 .. kOprojKh0Pages - 1, kh = 1 the rest (staggered per tile around kOprojKh0Pages,
// oproj_kh0_pages below: 9 / 6 and 10 / 5, the kh = 1 unit three or more pages shorter than its kh
// = 0 unit). The kh = 0 unit's epilogue waits for its own tile's ready flag, which completes a
// store / release / poll round trip after the kh = 1 unit's MMAs; with the shorter kh = 1 unit that
// flag is ready in time. Numerics: the FP32 tensor-core accumulation of the products, split into
// two partial sums at this K block pair (the split point sets the pair add's two addends, not its
// form); the kh = 0 unit's pages in two chains of at most 8 pages (pages 0 .. 7 in its
// accumulator, 8 .. kh0 - 1 in kTmemAccX), v = RN(RN(acc_kh0 + accx_kh0) + acc_kh1) in FP32 (the
// kh = 1 addend is its FP32 accumulator, pair_slice), then the one bf16 rounding of v.
constexpr int kOprojKh0Pages = 10;
// The split per tile, staggered: even tiles kOprojKh0Pages - kOprojKh0Stagger = 9 / 6, odd tiles
// kOprojKh0Pages = 10 / 5 (a 5-page kh = 1 unit still ends ahead of its slice's use). Without the
// stagger every kh = 0 unit would end its MMAs at the same time and the RS records of all 56 tiles
// would leave in one burst at the end of OPROJ; with the stagger the even tiles' records flow while
// the odd tiles' MMAs still run. Numerics: as for the split point above (the FP32 sums split at
// the tile's K block pair; the FP32 add of the two partials).
constexpr int kOprojKh0Stagger = 1;
// The long-split tiles: on rank r the tiles 7 r .. 7 r + 6 (AttnOwnersAll::owner_of_tile(tile) ==
// r, the rank's tiles in the all-rank owner geometry) take the longest kh = 0 units, 11 / 4, and so
// end last. Numerics: as above (the FP32 split point per tile and rank; these tiles' FP32 kh = 1
// addend covers pages 11 .. 14). The tile set is a function of (tile, rank) alone,
// independent of the instance's owner geometry (ia_tp7m_oproj_plan.h Owners: attention rank r owns
// 8 tiles, r of them in this set).
constexpr int kOprojKh0Local = 11;
constexpr int kOprojKh0RemoteOdd = kOprojKh0Pages; // the odd tiles 10 / 5
__host__ __device__ constexpr bool oproj_kh0_long(int tile, int rank) {
  return AttnOwnersAll::owner_of_tile(tile) == rank;
}
__host__ __device__ constexpr int oproj_kh0_pages(int tile, int rank) {
  return oproj_kh0_long(tile, rank) ? kOprojKh0Local
         : (tile & 1) != 0          ? kOprojKh0RemoteOdd
                                    : kOprojKh0Pages - kOprojKh0Stagger;
}
// A pass of more than two ring cycles (the kh = 0 unit's 9, 10 or 11 pages) is safe for the same
// reason: each ring slot's mma / sfa barrier advances once per page on the slot, the producer
// refills page j + 4 only after it observed page j's sfa and commit phases (so page j + 4's phases
// cannot complete before that observation), and commit(j + 4) and the scale warps' sfa arrivals of
// page j + 4 wait for the retire lane's ring empty arrival of page j (pass_mainloop's
// back-pressure), so neither the producer's nor the retire lane's parity waits on a slot can see
// the slot two phases ahead, whatever the pass's page count.
static_assert(ug::kQkMainUnitPages <= 2 * kRingSlots && ug::kQkTailUnitPages <= 2 * kRingSlots &&
                  kOprojKh0Pages + kOprojKh0Stagger <= 3 * kRingSlots &&
                  kOprojKh0Local <= 3 * kRingSlots && kOprojKh0RemoteOdd <= 3 * kRingSlots &&
                  ug::kWoPages - kOprojKh0RemoteOdd >= 1 && ug::kWoPages - kOprojKh0Local >= 1 &&
                  ug::kWoPages - (kOprojKh0Pages - kOprojKh0Stagger) <= 2 * kRingSlots &&
                  oproj_kh0_pages(0, -1) == kOprojKh0Pages - kOprojKh0Stagger &&
                  oproj_kh0_pages(7, 1) == kOprojKh0Local,
              "unit pass page counts (both staggered splits)");

static_assert(kCntOImage == 58 && kCntOprojPair == 59 &&
                  oproj_pair_arrivals() == pair_group_arrivals() &&
                  o_image_arrivals(kGroupTokens) == uint32_t(kGroupTokens) &&
                  kMaxGroups <= kCounterLineWords && kGroupTokens >= kMinGroupTokens,
              "the O-image gate and pair lines of the ABI's counter registry, one word per group");
static_assert(kOwnerChunks == Owners::kChunks && Owners::kRows == kTilesPerOwner * un::kTile &&
                  kAttnRsRecPerTok == 11 && kAttnRsRecElems == 6 &&
                  kAttnRsRecElems * (kAttnRsRecPerTok - 1) < 64 &&
                  kAttnRsRecElems * kAttnRsRecPerTok >= 64,
              "RS records: 11 six-row records per 64-row chunk, two chunks per Wo tile");
static_assert(arena::kOImgPages == ug::kWoPages && arena::kOImgKBlocks == 2 * ug::kWoPages &&
                  0 < kOprojKh0Pages - kOprojKh0Stagger &&
                  kOprojKh0Pages + kOprojKh0Stagger < arena::kOImgPages && kH == ug::kHidden,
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

// The unit's weight pages and its pass over the O image.
__device__ __forceinline__ ug::UnitPages unit_pages(const OprojUnit &u, int rank) {
  const int kh0 = oproj_kh0_pages(u.tile, rank);
  return u.kh == 0 ? ug::UnitPages{u.tile, 0, kh0} : ug::UnitPages{u.tile, kh0, ug::kWoPages - kh0};
}
__device__ __forceinline__ const uint8_t *unit_a_pages(const OprojArgs &a, const OprojUnit &u) {
  const ug::UnitPages up = unit_pages(u, a.rank);
  return a.wo_pages + ug::table_page_off(up.tile, up.page0, ug::kWoPages);
}
__device__ __forceinline__ un::BImage unit_b_image(const OprojArgs &a, const OprojUnit &u) {
  return un::BImage{
      a.arena + arena::kOImg,      a.arena + arena::kOImgSf, kNCap,
      unit_pages(u, a.rank).page0, group_tok0(u.grp),        group_tokens(a.n_tokens, u.grp)};
}
// A pages issued ahead of a unit's pass (the ring depth or the unit's pages).
__device__ __forceinline__ int unit_prefetch(const OprojUnit &u, int rank) {
  const int np = unit_pages(u, rank).npages;
  return np < kRingSlots ? np : kRingSlots;
}

// ---- producer side (all four producer warps) ----
// One unit: A pages prefetched .. unit_prefetch - 1 (the caller issued pages 0 .. prefetched - 1 of
// this unit, prefetched <= unit_prefetch), then the pass (producer warp 0 gates the B stages on the
// group's O-image word).
__device__ __forceinline__ void produce_unit(const OprojArgs &a, Producer &prod, un::UnitBState &bs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             const OprojUnit &u, int prefetched) {
  const ug::UnitPages up = unit_pages(u, a.rank);
  const uint8_t *pages = unit_a_pages(a, u);
  const int pf = unit_prefetch(u, a.rank);
  un::produce_a(prod, pages, prefetched, pf);
  const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
  const uint32_t target = counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use);
  auto gate = [&]() {
    while (!counter_reached(ld_relaxed_gpu(word), target)) {
    }
    un::operand_fence();
  };
  un::produce_pass(prod, bs, bars, bstage_s, pages, up.npages, pf, unit_b_image(a, u), gate);
}
// The CTA's units in the canonical order. first_prefetched: A pages of the CTA's first unit the
// caller issued ahead (oproj_prefetch_first), 0 otherwise.
__device__ __forceinline__ void oproj_produce(const OprojArgs &a, Producer &prod,
                                              un::UnitBState &bs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, int cta,
                                              int first_prefetched = 0) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
  bool first = true;
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p)) {
    produce_unit(a, prod, bs, bars, bstage_s, unit_at_position(p), first ? first_prefetched : 0);
    first = false;
  }
}
// The first npf (<= unit_prefetch) A pages of the CTA's first unit into the ring ahead of OPROJ,
// during ITEM (phase_item: at its end on an item-less CTA, during the O-image merge on a G = 1 item
// CTA; weights only, no gate); valid only when no other ring item is issued between this call and
// oproj_produce. Returns the pages issued (0: the CTA has no unit).
__device__ __forceinline__ int oproj_prefetch_first(const OprojArgs &a, Producer &prod, int cta,
                                                    int npf) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
  const int p = units.first();
  if (!units.valid(p))
    return 0;
  const OprojUnit u = unit_at_position(p);
  const int n = npf < unit_prefetch(u, a.rank) ? npf : unit_prefetch(u, a.rank);
  un::produce_a(prod, unit_a_pages(a, u), 0, n);
  return n;
}

// ---- consumer side (all 256 consumer threads) ----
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
  bool local;   // the owner is this rank (its own tiles)
  __device__ __forceinline__ void operator()(int tok0, int n, uint32_t staging_s, int tid) const {
    constexpr int kPerTok = 2 * kAttnRsRecPerTok;
    constexpr uint32_t kTokStaging = uint32_t(un::kTile) * 2u;
    static_assert(kPerTok <= 32, "a token's records are one warp instruction");
    uint8_t *base = inbox + Owners::inbox1_off(epoch, rank, chunk0, tok_base + tok0, 0);
    const int q = tid & 31;
    if (q < kPerTok) {
      const int c = q / kAttnRsRecPerTok, rec = q - c * kAttnRsRecPerTok;
      const uint32_t qoff = uint32_t(64 * c + kAttnRsRecElems * rec) * 2u;
#pragma unroll 1
      for (int t = tid >> 5; t < n; t += kConsumerWarps) {
        const uint32_t src = staging_s + uint32_t(t) * kTokStaging + qoff;
        const uint32_t w0 = lds_u32(src), w1 = lds_u32(src + 4u);
        const uint32_t w2 = rec + 1 < kAttnRsRecPerTok ? lds_u32(src + 8u) : 0u;
        // the rank's own tiles: the owner is this rank (its own inbox, read by its OWNER on this
        // GPU): a gpu-scope relaxed store (strong; morally strong with the OWNER's relaxed .sys
        // loads on this GPU); the remote owners' records at sys scope (st_rec)
        if (local)
          st_rec_gpu(base + size_t(t) * arena::kInbox1Tok + size_t(q) * 16, w0, w1, w2, epoch);
        else
          st_rec(base + size_t(t) * arena::kInbox1Tok + size_t(q) * 16, w0, w1, w2, epoch);
      }
    }
  }
};
static_assert(Owners::inbox1_off(0u, 1, 3, 0, 0) + size_t(kAttnRsRecPerTok) * 16 ==
                      Owners::inbox1_off(0u, 1, 4, 0, 0) &&
                  Owners::inbox1_off(0u, 1, 2, 1, 0) - Owners::inbox1_off(0u, 1, 2, 0, 0) ==
                      arena::kInbox1Tok,
              "a tile's two chunks are 22 consecutive records of a token; tokens kInbox1Tok apart");

// The (grp, tile) window of the slot's panel region (MegaArgs::panel_partial, kNCap x kH FP32,
// this kernel's OPROJ pair scratch: written by the tile's kh = 1 unit and read by its kh = 0 unit
// in the same call; other instances of the slot keep their own tag- and flag-polled records in the
// same region, so none of its lines is discarded): 64 KiB (kGroupTokens x kPairPitch floats) per
// (grp, tile) at (grp x 56 + tile) x 64 KiB, holding the FP32 slice (contiguous tokens, so the kh =
// 0 unit's bulk copies take a 64-token half of it in one copy). The tile's ready flag lies in the
// (1, tile) window (pair_flag below).
constexpr int kPairPitch = un::kTile; // floats per token of a slice
static_assert(size_t(tp7m_policy::oproj_groups(kNCap)) * kTiles * size_t(kGroupTokens) *
                      kPairPitch <=
                  size_t(kNCap) * kH,
              "every (group, tile) slice of a kNCap-token call lies inside the panel region");
__device__ __forceinline__ float *pair_slice(float *panel, int grp, int tile) {
  return panel + (size_t(grp) * kTiles + size_t(tile)) * size_t(kGroupTokens) * kPairPitch;
}
// The layer's slice: the kh = 1 unit's FP32 result (un::EpiStoreF32 at pitch kPairPitch), [token of
// the group][128 rows], 512 B per token, 64 KiB per 128-token slice (the whole window). The kh = 0
// add v = RN(RN(acc_kh0 + accx_kh0) + part) takes part = that FP32 value.
// The tile's ready flag: a 16-B record at the first bytes of the (1, tile) window, its own 128-B
// line, written by the tile's kh = 1 unit (thread 0: fence.release.gpu, then one
// st.relaxed.gpu.b128, after the consumer barrier that follows every slice store of the unit;
// pair_flag_publish) and polled by the tile's kh = 0 unit (consumer warp 6: every lane's
// ld.relaxed.gpu.b128 until all four words match, then its fence.acquire.gpu). The (1, tile)
// windows hold no slice of this instance: every call is one token group (oproj_groups(kNMax) == 1,
// asserted below). The kh = 1 unit also makes its kCntOprojPair arrival (the ABI's per-call count).
// The kh = 0 unit waits for its tile's flag at every N, not for the group's kCntOprojPair line:
// with the group line one late kh = 1 unit (e.g. on an item CTA that merged a token's G = 2
// segments) would hold every tile's kh = 0 unit; with the per-tile flag each kh = 0 unit waits for
// its own partner only.
static_assert(tp7m_policy::oproj_groups(tp7m_policy::kNMax) == 1 &&
                  size_t(2) * kTiles * size_t(kGroupTokens) * kPairPitch <= size_t(kNCap) * kH,
              "one token group: the (1, tile) windows lie in the panel region and hold no slice");
__device__ __forceinline__ uint32_t *pair_flag(float *panel, int tile) {
  return reinterpret_cast<uint32_t *>(pair_slice(panel, 1, tile));
}
// The record {pair_flag_tag(epoch), tile, kPairFlagMagic, epoch}. The panel region is the slot's,
// shared with the whole-range kernel and the other segments' instances, which store FP32 partials
// (MMA accumulators: finite, +-Inf or the canonical NaN 0x7FFFFFFF) and their own records at other
// offsets there. Word 2 is a non-canonical NaN, which no FP32 value of those writers equals, and
// word 3 the whole epoch, so a record of an earlier call of this instance (an older epoch) never
// matches; word 0 is nonfinite_tag(epoch) (ia_m3_sync.cuh), a NaN for every epoch. Writer and
// reader both take the words from here.
constexpr uint32_t kPairFlagMagic = 0x7FA5C3E1u;
static_assert((kPairFlagMagic & 0x7F800000u) == 0x7F800000u &&
                  (kPairFlagMagic & 0x007FFFFFu) != 0u && kPairFlagMagic != 0x7FFFFFFFu,
              "the flag's magic is an FP32 NaN other than the canonical one");
__device__ __forceinline__ uint32_t pair_flag_tag(uint32_t epoch) { return nonfinite_tag(epoch); }
__device__ __forceinline__ void pair_flag_publish(uint32_t *flag, int tile, uint32_t epoch) {
  asm volatile("fence.release.gpu;" ::: "memory");
  st_rec_gpu(flag, pair_flag_tag(epoch), uint32_t(tile), kPairFlagMagic, epoch);
}
__device__ __forceinline__ bool pair_flag_matches(uint64_t lo, uint64_t hi, int tile,
                                                  uint32_t epoch) {
  return lo == (uint64_t(pair_flag_tag(epoch)) | (uint64_t(uint32_t(tile)) << 32)) &&
         hi == (uint64_t(kPairFlagMagic) | (uint64_t(epoch) << 32));
}
// The kh = 0 unit's pass with the K-half-1 slice staged in shared memory during the pass's MMAs.
// With the tile's ready flag set before the kh = 0 MMAs end, slice loads issued only after the MMAs
// would put their L2 latency in front of the epilogue's first pre-rounding step. Consumer warp 6
// has no role in a pass's main loop (pass_mainloop: warps 0..3 scale feed, 5 retire, 7 MMAs; 4 and
// 6 wait acc_full), so before joining the pass it: waits slot_bar (the retire lane's one arrival
// right after its ring-empty arrival for page npages - 3: pages npages - 4 and npages - 3 retired,
// i.e. their MMAs and their scale-row reads completed; no later page of the unit enters their
// slots, the slots' next pages would be npages and npages + 1), acquires its tile's ready flag
// (every lane: relaxed polls, then fence.acquire.gpu), fences the async proxy (the slice is other
// CTAs' generic stores), arms pair_bar with the slice's bytes and bulk-copies tokens 0..63 of the
// slice (contiguous FP32 rows, pair_slice) into page npages - 4's slot and tokens 64.. into page
// npages - 3's slot, one copy each (lane 0; 32 KiB per 64 tokens). The epilogue (the staged
// epilogue with a pre-rounding add of the staged rows): every thread waits pair_bar (phase 0: one
// kh = 0 unit per CTA and launch) and forms per value v = RN(RN(acc + accx) + part): acc the
// pass's accumulator (pages 0 .. 7), accx the second chain's (pages 8 .. npages - 1, kTmemAccX;
// ia_attn_unit.cuh pass_mainloop), added in chain order, then part the slice's FP32 value (the
// K-half-1 accumulator). The slots are not used again in the call (OWNER uses no ring).
// One bulk copy per 64-token half, not per token (128 small 512-B copies per unit would cost their
// TMA issue); slot_bar, not parity waits on the slots' ring-empty phases (a waiter two phases
// behind would pass a wrong phase or hang).
static_assert(tp7m_policy::oproj_groups(tp7m_policy::kNMax) == 1,
              "one token group: one OPROJ unit per CTA and launch");
static_assert(kOprojKh0Pages - kOprojKh0Stagger >= 6,
              "pages npages - 4 and npages - 3 retire while the pass's last pages run");
static_assert(
    kOprojKh0Pages - kOprojKh0Stagger > un::kChainPages && kOprojKh0Local <= 2 * un::kChainPages &&
        ug::kWoPages - (kOprojKh0Pages - kOprojKh0Stagger) <= un::kChainPages,
    "every kh = 0 unit is two chains (pages 0 .. 7 and 8 .. npages - 1), every kh = 1 unit "
    "one chain of at most kChainPages pages");
template <class Rec>
__device__ __forceinline__ void
consume_kh0(Consumer &cons, un::UnitCState &cs, const un::BarAddrs &bars, uint32_t bstage_s,
            uint32_t tmem, int npages, int ntok, uint32_t staging_s, const float *slice,
            const uint32_t *flag, int tile, uint32_t epoch, uint32_t pair_bar, uint32_t slot_bar,
            Rec &&rec, int tid, int lane, int warp) {
  constexpr uint32_t kTokBytes = uint32_t(un::kTile) * 4u; // one token's 128 FP32 rows of the slice
  constexpr int kSlotToks = int(un::kStageGroup);          // 64 tokens per ring slot
  // consumer warp 6: SM sub-partition 2 (warp 4's sub-partition 0 hosts producer warp 0, the
  // B-stage refill issuer of the unit's page chain)
  constexpr int kPairWarp = 6;
  static_assert(uint32_t(kSlotToks) * kTokBytes <= kRingSlotBytes && 2 * kSlotToks >= un::kNPass &&
                    (kTokBytes % 16u) == 0u && uint32_t(kPairPitch) * 4u == kTokBytes,
                "two ring slots hold a pass's FP32 slice rows, 16-B aligned bulk copies");
  const uint32_t item0 = cons.item;
  if (warp == kPairWarp) {
    // both slots free: the retire lane's slot_bar arrival after page npages - 3 (phase 0: one kh =
    // 0 unit per launch; a parity wait on the slots' ring-empty phases is not safe for a waiter
    // that may fall two phases behind)
    mbar_wait_spin(slot_bar, 0u);
    // then the tile's ready flag (every lane acquires it, the copies' issuing lane among them; the
    // flag's release by the tile's kh = 1 unit follows every one of its slice stores) and the async
    // proxy fence: relaxed 16-B polls until all four words of the record match, then one acquire
    // fence per lane (the strong read that observed the record stored after the kh = 1 unit's
    // fence.release.gpu, followed by fence.acquire.gpu, is each lane's acquire; PTX memory model).
    // An ld.acquire.gpu per poll would be an L1 invalidation (CCTL.IVALL) per iteration on this SM
    // while its kh = 0 MMAs and page copies run.
    for (;;) {
      uint64_t lo, hi;
      ld_rec_gpu(flag, lo, hi);
      if (__all_sync(0xffffffffu, pair_flag_matches(lo, hi, tile, epoch)))
        break;
    }
    fence_acquire_gpu();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if (lane == 0)
      mbar_arrive_expect_tx(pair_bar, uint32_t(ntok) * kTokBytes);
    __syncwarp();
#pragma unroll 1
    for (int part = 0; part * kSlotToks < ntok; ++part) {
      const uint32_t item = item0 + uint32_t(npages - 4 + part), slot = item & (kRingSlots - 1);
      const uint32_t dst = cons.ring.ring_s + slot * kRingSlotBytes;
      const int t1 = ntok < (part + 1) * kSlotToks ? ntok : (part + 1) * kSlotToks;
      if (lane == 0) // the half's tokens are contiguous in the slice: one bulk copy
        bulk_g2s(dst, slice + size_t(part * kSlotToks) * kPairPitch,
                 uint32_t(t1 - part * kSlotToks) * kTokBytes, pair_bar);
    }
  }
  const uint32_t accb = un::pass_mainloop(cons, cs, bars, bstage_s, tmem, npages, lane, warp,
                                          un::mma_n(ntok), slot_bar, npages - 3);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::acc_col(accb);
  const uint32_t accx_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::kTmemAccX;
  const int row = 32 * (warp & 3) + lane;
  // the two chains' sum of 32 values in chain order, two at a time (FADD2: each half the scalar RN
  // add)
  const auto add_chain = [&](float (&v)[32], const float (&x)[32]) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float2 s2 =
          __fadd2_rn(make_float2(v[2 * k], v[2 * k + 1]), make_float2(x[2 * k], x[2 * k + 1]));
      v[2 * k] = s2.x;
      v[2 * k + 1] = s2.y;
    }
  };
  // The two 64-token groups (N <= 128: one or two) with the second group's accumulator load issued
  // right after the first group's staging (its tcgen05.ld in flight across the barrier and the
  // first group's record stores) and its staging rows in a second buffer, the B stages' first 16
  // KiB (bstage_s: every B stage copy of the pass landed and every MMA reading it completed -
  // acc_full, waited in pass_mainloop - so the bytes are free; the OWNER slab reuses them only
  // after the CTA barrier that follows OPROJ), so the first group's record stores need no barrier
  // before the second group's staging stores (the buffer choice changes no value, add, rounding,
  // store or record).
  static_assert(
      2 * int(un::kStageGroup) >= un::kNPass && un::kStagingBytes <= un::kBStageEnd,
      "at most two 64-token groups per pass; the second staging buffer inside the B stages");
  const auto add_slice = [&](int g, int tok0, int n, float (&v)[32]) {
    const uint32_t slot = (item0 + uint32_t(npages - 4 + g)) & (kRingSlots - 1);
    // token i of the chunk: the row's FP32 value at + 512 i (token-major staged rows; tok0 and n
    // are even: the passes' token counts are multiples of 8)
    const uint32_t src = cons.ring.ring_s + slot * kRingSlotBytes +
                         uint32_t(tok0 - g * kSlotToks) * kTokBytes + uint32_t(row) * 4u;
#pragma unroll
    for (int k = 0; k < 16; ++k)
      if (2 * k < n) {
        // tokens 2 k, 2 k + 1: the two adds by one FADD2 (each half the scalar RN add: the same
        // bits)
        const float p0 = lds_f32(src + uint32_t(2 * k) * kTokBytes),
                    p1 = lds_f32(src + uint32_t(2 * k + 1) * kTokBytes);
        const float2 s2 = __fadd2_rn(make_float2(v[2 * k], v[2 * k + 1]), make_float2(p0, p1));
        v[2 * k] = s2.x;
        v[2 * k + 1] = s2.y;
      }
  };
  const int tokA = 32 * (warp >> 2), tokB = int(un::kStageGroup) + 32 * (warp >> 2);
  const bool hasA = tokA < ntok, hasB = tokB < ntok; // warp-uniform
  float vb[32], vbx[32];
  if (hasA) {
    float va[32], vax[32];
    attn::tmem_ld_x32(acc_s + uint32_t(tokA), va);
    attn::tmem_ld_x32(accx_s + uint32_t(tokA), vax);
    mbar_wait_spin(pair_bar, 0u);
    attn::tc_ld_wait();
    add_chain(va, vax);
    add_slice(0, tokA, min(32, ntok - tokA), va);
    un::stage_bf16_chunk(staging_s, 0, tokA, ntok, row, va);
  }
  if (hasB) { // retired by the tcgen05.wait::ld below
    attn::tmem_ld_x32(acc_s + uint32_t(tokB), vb);
    attn::tmem_ld_x32(accx_s + uint32_t(tokB), vbx);
  }
  consumer_sync();
  rec(0, min(int(un::kStageGroup), ntok), staging_s, tid);
  if (ntok > int(un::kStageGroup)) { // block-uniform
    if (hasB) {
      __syncwarp(); // (the record stores above diverge by lane; tcgen05.wait::ld is
                    // warp-collective)
      attn::tc_ld_wait();
      add_chain(vb, vbx);
      add_slice(1, tokB, min(32, ntok - tokB), vb);
      un::stage_bf16_chunk(bstage_s, 1, tokB, ntok, row, vb);
    }
    consumer_sync();
    rec(int(un::kStageGroup), ntok - int(un::kStageGroup), bstage_s, tid);
  }
  consumer_sync();
  un::pass_acc_release(bars, accb, lane);
}
// One unit.
__device__ __forceinline__ void consume_unit(const OprojArgs &a, Consumer &cons, un::UnitCState &cs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             uint32_t staging_s, uint32_t tmem, const OprojUnit &u,
                                             int tid, int lane, int warp, uint32_t pair_bar) {
  const int npages = unit_pages(u, a.rank).npages, tok0 = group_tok0(u.grp);
  const int ntok = group_tokens(a.n_tokens, u.grp);
  float *slice = pair_slice(a.panel, u.grp, u.tile);
  uint32_t *word = pair_word(a.arena, a.n_requests, u.grp);
  if (u.kh == 1) {
    un::consume_pass(cons, cs, bars, bstage_s, tmem, npages, ntok,
                     un::EpiStoreF32{slice, kPairPitch}, lane, warp, un::mma_n(ntok));
    // every consumer thread's slice stores (and its loads of the accumulator) precede the releases:
    // the tile's ready flag (the one its kh = 0 unit waits for), then the unit's kCntOprojPair
    // arrival (the ABI's count). The kh = 0 unit reads the slice by bulk copies: each writer fences
    // its generic stores to the async proxy before the consumer barrier that precedes the releases
    attn::fence_proxy_async_global();
    consumer_sync();
    if (tid == 0) {
      pair_flag_publish(pair_flag(a.panel, u.tile), u.tile, a.epoch);
      red_release_gpu_add(word, 1u);
    }
  } else {
    const RsRecords rec{a.owners[tile_owner(u.tile)], a.rank, a.epoch, tok0, tile_chunk0(u.tile),
                        tile_owner(u.tile) == a.rank};
    consume_kh0(cons, cs, bars, bstage_s, tmem, npages, ntok, staging_s, slice,
                pair_flag(a.panel, u.tile), u.tile, a.epoch, pair_bar,
                pair_bar + 8u /* g_tp7m_pair_bars[1] */, rec, tid, lane, warp);
  }
}
// The CTA's units in the canonical order (the producers' order). The CTA's last unit ends with a
// consumer barrier after every TMEM load and staging read of the phase (kh = 1: the release
// barrier; kh = 0: the staged epilogue's), so the caller may reuse the op scratch and the tensor
// memory columns once this returns.
__device__ __forceinline__ void oproj_consume(const OprojArgs &a, Consumer &cons,
                                              un::UnitCState &cs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, uint32_t staging_s, uint32_t tmem,
                                              int cta, int tid, int lane, int warp,
                                              uint32_t pair_bar) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p))
    consume_unit(a, cons, cs, bars, bstage_s, staging_s, tmem, unit_at_position(p), tid, lane, warp,
                 pair_bar);
}

} // namespace tp7m_oproj
} // namespace m3ia
