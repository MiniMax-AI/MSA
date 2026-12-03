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
// Units (ia_tp7m_oproj_plan.h): (grp, tile, kh), one pass over the group's tokens of kh0 (kh = 0,
// pages 0 .. kh0 - 1) or 15 - kh0 (kh = 1, pages kh0 .. 14) pages, kh0 = kOprojKh0Pages = 8 at
// every N (the packer's halves 8 / 7, the whole-range kernel's split; unit_pages); a CTA runs its
// units in the canonical order (deadlock freedom).
//   producer warps: per unit the first min(2, pages) A pages (kh = 0) or min(4, pages), the whole
//     ring (kh = 1), ahead of the gate (weights only, unit_prefetch; produce_pass's first
//     iterations then fill the rest of the ring before the gate too, ptid 0 not waiting for it; on
//     a CTA without a static item a kh = 0 unit's page 1 once its page 0 landed and its pages 2, 3
//     once page 1 landed, produce_unit), then the pass; producer warp 9 (all 32 lanes) polls the
//     gate, kCntOImage word grp >= tokens of the group x use, followed by the operand fence
//     (generic stores of other CTAs -> bulk copies), and ptid 32 issues the B stages;
//   kh = 1, consumers: the pass with the register epilogue, the FP32 result (unrounded: two
//     tokens per record) stored into the panel buffer (MegaArgs::panel_partial) as tagged 16-B
//     records (the epoch and rec_tag(epoch); EpiPairRec, layout below; only the records that hold
//     one of the chunk's tokens, pair_recs_of); a consumer barrier, then one relaxed reduction
//     (red.relaxed.gpu) on kCntOprojPair word grp (the protocol's arrival; the OWNER start gate
//     polls it on every CTA, a scheduling gate only: the pair and RS records validate themselves),
//     made by thread 0 of the CTA's last unit after the consumers' OWNER hand-off (consume_unit's
//     defer, ia_tp7m_oproj_phase.cuh phase_oproj);
//   kh = 0, consumers: the pass with the staged epilogue; its pre-rounding hook (PairRecPre, whose
//     record loads PairRecLate issues late in the pass) polls its own partner's records (those that
//     hold one of the chunk's tokens) until every record carries the call's epoch and tag and adds
//     the K-half-1 partial in FP32, v = RN(acc_kh0 + acc_kh1) (pair_val), before the bf16 rounding;
//     the record hook forms the RS records of the tile's owner (owner 1 + tile / 8, chunks 2 (tile
//     % 8) and 2 (tile % 8) + 1: the owner geometry of the instance, ia_tp7m_oproj_plan.h Owners).
// RS record (the single-request package's format, read by every owner's OWNER): owner o's main IA
// arena at Owners::inbox1_off(epoch, src = rank, chunk, token, rec), rec < 11: words 0..2 = rows 6
// rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs (the lower row in the low half; rec 10: rows
// 60..63, word 2 = 0), word 3 = the slot epoch; st.relaxed.sys 16-B single-copy stores (the tag
// validates the data).
// Pair buffer reuse: each tile's records are written once per call by its kh = 1 unit and read by
// its kh = 0 unit until they carry the call's epoch and tag, so a call has no WAR on it; the
// next call on the slot runs pool >= 3 layers later (ia_m3_abi.h "Launch order"). The pair line and
// the O-image gate are monotonic counters of the call's set B (targets = per-call arrivals x use
// count).
// Caller (phase_oproj): the unit engine's state (Producer / Consumer ring items, UnitCState's pass
// count and slot parities, the Bars) continues from the PROJ phase of the CTA; the B stage counts
// restart at 0 with the phase's compact barriers. The B stages and the bf16 staging lie in the op
// scratch and the tensor memory columns [0, 128), [256, 288) and [432, 464) are used: both must be
// free at the CTA's first B stage and first MMA (the phase before OPROJ ends with a CTA barrier).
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
static_assert(kOwnerChunks == Owners::kChunks && Owners::kRows == kTilesPerOwner * un::kTile &&
                  kAttnRsRecPerTok == 11 && kAttnRsRecElems == 6 &&
                  kAttnRsRecElems * (kAttnRsRecPerTok - 1) < 64 &&
                  kAttnRsRecElems * kAttnRsRecPerTok >= 64,
              "RS records: 11 six-row records per 64-row chunk, two chunks per Wo tile");
static_assert(arena::kOImgPages == ug::kWoPages && arena::kOImgKBlocks == 2 * ug::kWoPages &&
                  ug::kWoHalfPages0 + ug::kWoHalfPages1 == arena::kOImgPages && kH == ug::kHidden,
              "the O image's 15 pages are the K of the Wo unit table");

// The OPROJ units of the instance's calls: one token group of at most 64 tokens, one pass on the
// unit engine's B stages (their barriers are initialized at ITEM's end, ia_tp7m_item_phase.cuh
// phase_item).
static_assert(tp7m_policy::kNMax <= un::kCompactTokens && tp7m_policy::kNMax <= kGroupTokens,
              "one token group per call, one pass on the 64-token B stages");

// The K split (numerics: the FP32 partition of the K sum): K half 0 is pages 0 .. 7
// (kOprojKh0Pages), K half 1 pages 8 .. 14, the packer's halves 8 / 7 at every N of the instance,
// the whole-range kernel's split, so that each K half is one FP32 tensor memory accumulation chain
// of at most 64 K32 steps (64 and 56 K32 steps).
constexpr int kOprojKh0Pages = ug::kWoHalfPages0;
static_assert(kOprojKh0Pages == 8 && ug::kWoPages - kOprojKh0Pages == 7 &&
                  kOprojKh0Pages * (ug::kPageK / 32) == 64 &&
                  (ug::kWoPages - kOprojKh0Pages) * (ug::kPageK / 32) == 56,
              "the K split: 8 / 7 pages, chains of 64 and 56 K32 steps");
struct OprojArgs {
  uint8_t *arena;           // this rank's main IA arena of the slot: counter set B, the O image
  uint8_t *const *owners;   // the eight ranks' main IA arenas (MegaArgs::result_peers): inbox1
  const uint8_t *wo_pages;  // MegaArgs::wo_unit_pages: 56 tiles x 15 unit pages
  float *panel;             // MegaArgs::panel_partial: the pair buffer (EpiPairRec records)
  int rank;                 // the RS records' source (1..7)
  int n_tokens, n_requests; // the call's shape (the request table)
  uint32_t epoch;           // the slot epoch after the entry advance: record tags, inbox bank
  uint32_t use;             // the use count of set B after the entry advance: counter targets
};
// am: the main panel's arguments (a __grid_constant__ parameter, so that owners points into the
// parameter space).
__device__ __forceinline__ OprojArgs oproj_args(const MegaArgs &am, int n_tokens, int n_requests,
                                                uint32_t epoch, uint32_t use) {
  return OprojArgs{am.peers[am.rank],
                   am.result_peers,
                   am.wo_unit_pages,
                   am.panel_partial,
                   am.rank,
                   n_tokens,
                   n_requests,
                   epoch,
                   use};
}

__device__ __forceinline__ uint32_t *o_image_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOImage).word + grp;
}
__device__ __forceinline__ uint32_t *pair_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOprojPair).word + grp;
}

// The unit's weight pages and its pass over the O image. K split of a Wo tile: kh = 0 pages 0 ..
// kh0 - 1, kh = 1 the rest, kh0 = kOprojKh0Pages (above). Each kh = 0 unit waits for its own
// K-half-1 partner's records (PairRecPre) in its epilogue, after its own pass. Numerics: the FP32
// sum v = RN(acc_kh0 + acc_kh1) over the call's K partition (the split changes the last bits of the
// attention rows).
__device__ __forceinline__ ug::UnitPages unit_pages(const OprojUnit &u) {
  return u.kh ? ug::UnitPages{u.tile, kOprojKh0Pages, ug::kWoPages - kOprojKh0Pages}
              : ug::UnitPages{u.tile, 0, kOprojKh0Pages};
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
  // K-half-0 units: two pages before the O-image gate (the scale feed's minimum): their pages come
  // from HBM, which serves the K gathers during ITEM (produce_pass issues the next ones into the
  // free ring slots before the gate: ptid 0 does not wait for it; on a CTA without a static item
  // one page at a time, produce_unit). K-half-1 units (group 0: on item CTAs; their post-ring pages
  // L2-prefetched by the item-free CTAs, ia_tp7m_oproj_phase.cuh oproj_prefetch_item_kh1): the
  // whole ring (four pages) before the gate, so fewer of their pages remain after it
  const int pf_gate = u.kh ? int(kRingSlots) : 2;
  return np < pf_gate ? np : pf_gate;
}

// ---- producer side (all four producer warps) ----
// One unit: its first unit_prefetch A pages, then the pass (producer warp 9 gates the B stages on
// the group's O-image word). first: the CTA's first unit; item_free: the CTA holds no static item.
__device__ __forceinline__ void produce_unit(const OprojArgs &a, Producer &prod, un::UnitBState &bs,
                                             uint32_t bstage_s, const OprojUnit &u, bool first,
                                             bool item_free = false) {
  const ug::UnitPages up = unit_pages(u);
  const uint8_t *pages = unit_a_pages(a, u);
  const int pf = unit_prefetch(u);
  const uint32_t item0 = prod.item; // ring item of the unit's page 0 (issued below)
  // such a unit's first two pre-gate pages one at a time as well: page 1 leaves once page 0 landed
  // (the ring full barrier of item0, waited by producer warps 8, 10, 11; warp 9 arrives on page 1
  // at once), so the item-free CTAs put one page each instead of two into the HBM queues at ITEM's
  // start, beside the items' first K gathers
  const bool pace = u.kh == 0 && item_free && first && pf > 1;
  if (pace) {
    un::produce_a(prod, pages, 0, 1);
    if ((prod.ptid >> 5) != 1)
      mbar_wait(prod.ring.full_s + (item0 & (kRingSlots - 1)) * 8u, (item0 >> 2) & 1u);
    un::produce_a(prod, pages, 1, pf);
  } else {
    un::produce_a(prod, pages, 0, pf);
  }
  // a K-half-0 unit on a CTA without a static item reaches OPROJ at ITEM's start, while the items'
  // first K gathers load from HBM: its next pre-gate pages (produce_pass's first in-loop pages 2,
  // 3, issued by ptid 0 of warp 8) leave once its last paced page landed (the ring full barrier: an
  // event, not a duration), by a wait of producer warps 8, 10, 11; warp 9 (the gate poll, the B
  // stages) enters the pass at once. Whole warps only (produce_pass: no thread of a warp delayed
  // alone). The phase waited for completes with the copy and the four warps' arrivals issued above;
  // the slot's next phase needs the consumers' release of that page, which follows it. (with the
  // paced first pages above, the wait is for the last of them, page pf - 1)
  if (u.kh == 0 && item_free && first && pf > 0 && (prod.ptid >> 5) != 1) {
    const uint32_t it = pace ? item0 + uint32_t(pf - 1) : item0;
    mbar_wait(prod.ring.full_s + (it & (kRingSlots - 1)) * 8u, (it >> 2) & 1u);
  }
  const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
  const uint32_t target = counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use);
  auto gate = [&]() {
    while (!counter_reached(ld_relaxed_gpu(word),
                            target)) { // the gate's poll (warp 9's 32 lanes), no back-off sleep
    }
    un::operand_fence();
  };
  un::produce_pass(prod, bs, bstage_s, pages, up.npages, pf, unit_b_image(a, u), gate);
}
// The CTA's units in the canonical order.
__device__ __forceinline__ void oproj_produce(const OprojArgs &a, Producer &prod,
                                              un::UnitBState &bs, uint32_t bstage_s, int cta) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
  bool first = true;
  const bool item_free = tp7m_policy::static_item_of_cta(a.n_tokens, cta) < 0;
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p)) {
    produce_unit(a, prod, bs, bstage_s, unit_at_position(p), first, item_free);
    first = false;
  }
}

// ---- the K-half-1 partials as self-validating records (the pair buffer's layout in this instance)
// The K-half-1 unit of tile t stores its result as 16-B records in the pair buffer: record (chunk
// c, k, row r) of tile t at panel + t kPairTileBytes + ((c kPairRecs + k) 128 + r) 16 = {FP32 value
// of token 32 c + 2 k, FP32 value of token 32 c + 2 k + 1 (row r), the call's slot epoch e,
// rec_tag(e) (ia_m3_sync.cuh)}, stored as one 16-B single-copy store (st.relaxed.gpu.b128). Its
// K-half-0 partner (same tile) reads exactly the records of its rows and chunks with 16-B loads
// (ld.relaxed.gpu.b128) until every one carries both e and rec_tag(e), and uses no value before
// that; it depends on its own partner only (not on the pair line of all 56 K-half-1 units: no
// counter poll and acquire before its loads). The poll is unbounded: every call runs every tile's
// K-half-1 unit once (ia_tp7m_oproj_plan.h), and that unit writes every record its partner reads
// (pair_recs_of of the same token count). The K-half-1 unit also makes the pair line arrival of the
// protocol (a consumer barrier after its record stores, then thread 0's relaxed reduction), one per
// unit. v = RN(acc_kh0 + acc_kh1) (pair_val). The pair buffer (MegaArgs::panel_partial) is the
// slot's, shared with the other instances of the slot: why no word they leave there passes the
// check is stated at rec_tag.
constexpr int kPairChunks = 2; // 32-token chunks of the instance's one token group (N <= 64)
constexpr int kPairRecs = 16;  // records of a (row, chunk): 2 tokens each (FP32)
constexpr size_t kPairTileBytes = size_t(kPairChunks) * kPairRecs * un::kTile * 16;
static_assert(tp7m_policy::kNMax <= 32 * kPairChunks && 2 * kPairRecs == 32 &&
                  kPairTileBytes == 65536u &&
                  size_t(kTiles) * kPairTileBytes <= size_t(kNCap) * size_t(kH) * 4,
              "the pair records of the instance's one token group: 16-B records, 2 tokens each, "
              "64 KiB per tile, inside the pair buffer");
// The 56 tiles' records end at 56 x 64 KiB = 3,670,016 B, the first byte of attn_b9_16's flag
// windows: its tile t's ready flag lies at pair_slice(panel, 1, t) = (1 x 56 + t) x 128 tokens x
// 128 rows x 4 B (= 3,670,016 B for t = 0), so the pair records overlap only its FP32 slices (group
// 0).
static_assert(size_t(kTiles) * kPairTileBytes == size_t(3670016) &&
                  size_t(3670016) == size_t(1 * 56 + 0) * 128u * 128u * 4u && kTiles == 56,
              "the pair records end where attn_b9_16's (1, tile) flag windows start");
// Records of a (row, chunk) that hold a token of the chunk's n <= 32 (record k: tokens 2 k, 2 k +
// 1): the K-half-1 unit stores and its partner reads only these (a short last chunk, e.g. 8 tokens
// at N = 40, takes 4 of the 16).
__device__ __forceinline__ int pair_recs_of(int n) {
  return (n + 1) / 2 < kPairRecs ? (n + 1) / 2 : kPairRecs;
}
// The K-half-1 partial travels unrounded: record k holds tokens 2 k, 2 k + 1 of the row as FP32
// values (words 0, 1). The K-half-0 unit adds the FP32 value to its FP32 accumulator before its own
// bf16 rounding: v = RN(acc_kh0 + acc_kh1). Token i of the chunk: record i / 2, word i % 2 (i a
// compile-time index in the callers' unrolled loops).
__device__ __forceinline__ float pair_val(int i, const uint64_t (&lo)[kPairRecs]) {
  return __uint_as_float((i & 1) ? uint32_t(lo[i >> 1] >> 32) : uint32_t(lo[i >> 1]));
}
// Words 2, 3 of a record of the call of slot epoch e.
__device__ __forceinline__ uint64_t pair_rec_hi(uint32_t epoch) {
  return uint64_t(epoch) | (uint64_t(rec_tag(epoch)) << 32);
}
struct EpiPairRec { // K-half-1 epilogue: the records of (row, 32-token chunk tok0 / 32)
  uint8_t *tile;
  uint32_t epoch; // the call's slot epoch
  __device__ __forceinline__ void operator()(int row, int tok0, int n, const float (&v)[32]) const {
    uint8_t *p = tile + (size_t(tok0 >> 5) * kPairRecs * un::kTile + size_t(row)) * 16;
    const int nrec = pair_recs_of(n);
    const uint32_t tag = rec_tag(epoch);
#pragma unroll
    for (int k = 0; k < kPairRecs; ++k)
      if (k < nrec)
        st_rec_gpu(p + size_t(k) * un::kTile * 16, __float_as_uint(v[2 * k]),
                   __float_as_uint(v[2 * k + 1]), epoch, tag);
  }
};
// The kh = 0 pre-rounding hook with the record loads issued late in the unit's pass (issue(),
// called by PairRecLate, pass_mainloop's late hook: the K-half-1 partner has fewer pages, so its
// records are usually stored by then); the epilogue re-issues the records whose words 2, 3 are not
// yet the call's together, until all are (each record validates itself), then adds the partner's
// FP32 values, v = RN(v + partial) per element.
struct PairRecPre {
  const uint8_t *tile;
  uint32_t epoch; // the call's slot epoch
  uint64_t lo[kPairRecs], hi[kPairRecs];
  __device__ __forceinline__ const uint8_t *rec0(int row, int tok0) const {
    return tile + (size_t(tok0 >> 5) * kPairRecs * un::kTile + size_t(row)) * 16;
  }
  // the chunk's records that hold one of its n tokens (pair_recs_of); the others are not read:
  // their values stay 0 and their words 2, 3 pass the check (they only add 0 to values past the
  // chunk's tokens, which are never stored)
  __device__ __forceinline__ void issue(int row, int tok0, int n) {
    const uint8_t *p = rec0(row, tok0);
    const int nrec = pair_recs_of(n);
    const uint64_t want = pair_rec_hi(epoch);
#pragma unroll
    for (int k = 0; k < kPairRecs; ++k) {
      lo[k] = 0u;
      hi[k] = want;
      if (k < nrec)
        ld_rec_gpu(p + size_t(k) * un::kTile * 16, lo[k], hi[k]);
    }
  }
  __device__ __forceinline__ void operator()(int row, int tok0, int n, float (&v)[32]) {
    const uint8_t *p = rec0(row, tok0);
    const uint64_t want = pair_rec_hi(epoch);
    for (;;) {
      bool all = true;
#pragma unroll
      for (int k = 0; k < kPairRecs; ++k)
        all = all && hi[k] == want;
      if (all)
        break;
#pragma unroll
      for (int k = 0; k < kPairRecs; ++k)
        if (hi[k] != want)
          ld_rec_gpu(p + size_t(k) * un::kTile * 16, lo[k], hi[k]);
    }
    // v += the partner's values as one add.rn.f32x2 per pair (each element the IEEE add.rn, no
    // .ftz: bitwise __fadd_rn); the pairs past the chunk's n tokens are added too, their values are
    // never stored (the staging writes tokens < n only)
    (void)n;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
      const float p0 = pair_val(i, lo), p1 = pair_val(i + 1, lo);
      uint64_t A, B, D;
      asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(v[i]), "f"(v[i + 1]));
      asm("mov.b64 %0, {%1, %2};" : "=l"(B) : "f"(p0), "f"(p1));
      asm("add.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(B));
      asm("mov.b64 {%0, %1}, %2;" : "=f"(v[i]), "=f"(v[i + 1]) : "l"(D));
    }
  }
};
struct PairRecLate { // pass_mainloop's late hook of a K-half-0 unit: the thread's partner records
                     // go out
  PairRecPre *pre;
  int row, tok0, ntok;
  __device__ __forceinline__ void operator()() const {
    if (tok0 < ntok)
      pre->issue(row, tok0, ntok - tok0 < 32 ? ntok - tok0 : 32);
  }
};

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
  __device__ __forceinline__ void operator()(int tok0, int n, uint32_t staging_s, int tid) const {
    constexpr int kPerTok = 2 * kAttnRsRecPerTok;
    constexpr uint32_t kTokStaging = uint32_t(un::kTile) * 2u;
    static_assert(kPerTok <= 32, "a token's records are one warp instruction");
    uint8_t *base = inbox + Owners::inbox1_off(epoch, rank, chunk0, tok_base + tok0, 0);
    const int q = tid & 31;
    if (q < kPerTok) {
      const int c = q / kAttnRsRecPerTok, rec = q - c * kAttnRsRecPerTok;
      const uint32_t qoff = uint32_t(64 * c + kAttnRsRecElems * rec) * 2u;
      // the warp's tokens t = w, w + 8, .. (n <= kStageGroup = 64: at most 8): every staging word
      // loaded first, then the records stored in token order (each store waited for no load; the
      // same records, values and order as one token at a time)
      constexpr int kTokPerWarp = int(un::kStageGroup) / kConsumerWarps;
      static_assert(kTokPerWarp * kConsumerWarps == int(un::kStageGroup),
                    "a staged group's tokens over the 8 warps");
      uint32_t w0[kTokPerWarp], w1[kTokPerWarp], w2[kTokPerWarp];
#pragma unroll
      for (int i = 0; i < kTokPerWarp; ++i) {
        const int t = (tid >> 5) + kConsumerWarps * i;
        w0[i] = w1[i] = w2[i] = 0u;
        if (t < n) {
          const uint32_t src = staging_s + uint32_t(t) * kTokStaging + qoff;
          w0[i] = lds_u32(src);
          w1[i] = lds_u32(src + 4u);
          w2[i] = rec + 1 < kAttnRsRecPerTok ? lds_u32(src + 8u) : 0u;
        }
      }
#pragma unroll
      for (int i = 0; i < kTokPerWarp; ++i) {
        const int t = (tid >> 5) + kConsumerWarps * i;
        if (t < n)
          st_rec(base + size_t(t) * arena::kInbox1Tok + size_t(q) * 16, w0[i], w1[i], w2[i], epoch);
      }
    }
  }
};
static_assert(Owners::inbox1_off(0u, 1, 3, 0, 0) + size_t(kAttnRsRecPerTok) * 16 ==
                      Owners::inbox1_off(0u, 1, 4, 0, 0) &&
                  Owners::inbox1_off(0u, 1, 2, 1, 0) - Owners::inbox1_off(0u, 1, 2, 0, 0) ==
                      arena::kInbox1Tok,
              "a tile's two chunks are 22 consecutive records of a token; tokens kInbox1Tok apart");

// One unit. defer: the unit is the CTA's last one; a K-half-1 unit then leaves its pair line
// arrival to the caller and returns the word (nullptr otherwise): the caller makes it after its
// OWNER hand-off (ia_tp7m_oproj_phase.cuh phase_oproj), so that the arrival does not delay the
// CTA's producer OWNER worker. The arrival (a relaxed reduction: it orders no data, every pair
// record validates itself) follows every consumer thread's record stores (the consumer barrier
// below).
__device__ __forceinline__ uint32_t *consume_unit(const OprojArgs &a, Consumer &cons,
                                                  un::UnitCState &cs, const un::BarAddrs &bars,
                                                  uint32_t bstage_s, uint32_t staging_s,
                                                  uint32_t tmem, const OprojUnit &u, int tid,
                                                  int lane, int warp, bool defer = false) {
  const int npages = unit_pages(u).npages, tok0 = group_tok0(u.grp);
  const int ntok = group_tokens(a.n_tokens, u.grp);
  uint32_t *word = pair_word(a.arena, a.n_requests, u.grp);
  uint8_t *pair_tile = reinterpret_cast<uint8_t *>(a.panel) + size_t(u.tile) * kPairTileBytes;
  if (u.kh == 1) {
    const EpiPairRec st{pair_tile, a.epoch};
    un::consume_pass(cons, cs, bars, bstage_s, tmem, npages, ntok, st, lane, warp);
    // every consumer thread's pair record stores (and its loads of the accumulator) precede the
    // arrival
    consumer_sync();
    if (defer)
      return word;
    if (tid == 0)
      red_relaxed_gpu_add(word, 1u);
  } else {
    const RsRecords rec{a.owners[tile_owner(u.tile)], a.rank, a.epoch, tok0, tile_chunk0(u.tile)};
    // the epilogue's (row, 32-token chunk) of this thread (consume_pass_staged_pre: row 32 (warp
    // & 3) + lane, chunk tokens 32 (warp >> 2) .., one 64-token group): its partner records go out
    // late in the pass (PairRecLate)
    static_assert(tp7m_policy::kNMax <= int(un::kStageGroup),
                  "one staged token group per K-half-0 pass");
    PairRecPre pre{pair_tile, a.epoch, {}, {}};
    PairRecLate late{&pre, 32 * (warp & 3) + lane, 32 * (warp >> 2), ntok};
    un::consume_pass_staged_pre(cons, cs, bars, bstage_s, tmem, npages, ntok, staging_s, pre, rec,
                                tid, lane, warp, &late);
  }
  return nullptr;
}
// The CTA's units in the canonical order (the producers' order). The CTA's last unit ends with a
// consumer barrier after every TMEM load and staging read of the phase (kh = 1: the barrier after
// its record stores; kh = 0: the staged epilogue's), so the caller may reuse the op scratch and the
// tensor memory columns once this returns. Returns the pair line word whose arrival the CTA's last
// unit (a K-half-1 unit) left to the caller (consume_unit's defer), nullptr when there is none: the
// caller's thread 0 makes that arrival (red.relaxed.gpu + 1), once per call.
__device__ __forceinline__ uint32_t *oproj_consume(const OprojArgs &a, Consumer &cons,
                                                   un::UnitCState &cs, const un::BarAddrs &bars,
                                                   uint32_t bstage_s, uint32_t staging_s,
                                                   uint32_t tmem, int cta, int tid, int lane,
                                                   int warp) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
  uint32_t *deferred = nullptr;
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p))
    deferred = consume_unit(a, cons, cs, bars, bstage_s, staging_s, tmem, unit_at_position(p), tid,
                            lane, warp, !units.valid(units.next(p)));
  return deferred;
}

} // namespace tp7m_oproj
} // namespace m3ia
