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
// Units (ia_tp7m_oproj_plan.h): (grp, tile, kh), one 128-token pass of k0 (kh = 0, pages 0 .. k0 -
// 1) or L - k0 (kh = 1, pages k0 .. L - 1; L = wo_live_pages(ta) = 14 at ta = 2, 15 at ta = 3 / 4)
// pages, k0 = tp7m_policy::oproj_kh0_pages_live(N, L) (9 at L = 14, i.e. ta = 2, else
// oproj_kh0_pages(N) = 10 at every N of this instance); every OPROJ pass is a dual pass
// (ia_attn_unit.cuh pass_mainloop: page j issued by MMA lane j mod 2 into sub-accumulator j mod 2
// of the pass's accumulator, the two summed with round-to-nearest in the epilogue: kh = 0 pages 0,
// 2, 4, 6, 8 and 1, 3, 5, 7, 9; kh = 1 pages k0, k0 + 2, .. and k0 + 1, ..; no truncating TMEM
// chain longer than 5 pages). K chains at every N = 16 / 24 / 32 (one token group per call; 8 K32
// steps per page): kh = 0 5 + 5 pages (40 + 40 K32 steps) at L = 15, 5 + 4 (40 + 32) at L = 14; kh
// = 1 3 + 2 pages (24 + 16 K32 steps); the kh = 1 unit's FP32 value is added to the kh = 0 unit's
// FP32 value (PairAdd) before the one BF16 rounding. A CTA runs its units in the canonical order
// (deadlock freedom).
//   producer warps: per unit the first min(3, pages) A pages ahead of the gate (unit_prefetch;
//     weights only), then the pass; each gate lane (lane 2 or 3 of a producer warp, one gate-time B
//     stage each; ptid 34 also issues the refills of pages 8, 9) polls kCntOImage word grp >=
//     tokens of the group x use itself (or leaves on the CTA's O-image gate flag, set by a gate
//     lane that saw the word at target: ia_attn_unit.cuh gate_wait), followed by its own operand
//     fence (generic stores of other CTAs -> bulk copies);
//   kh = 1, consumers: the pass with the register epilogue, the FP32 result stored into the panel
//     buffer (MegaArgs::panel_partial, [kNCap][kH] FP32) at [token][128 tile + row]; a consumer
//     barrier, then one red.release.gpu on kCntOprojPair word grp;
//   kh = 0, consumers: the pass with the staged epilogue; every consumer warp with tokens in its
//     half-pass chunk (all eight at N <= 32) waits for kCntOprojPair word grp >= 56 x use in the
//     hook before the acc_full wait (PairAdd::prefetch: consumer warps 5 and 7 poll the word
//     independently and either one publishes it to the CTA's other consumer warps through the pair
//     flag, release / acquire at CTA scope; the MMAs of the unit run first) and loads its K-half-1
//     values, and the pre-rounding hook adds the K-half-1 partial, v = RN(RN(sub0 + sub1) +
//     part_kh1), before the bf16 rounding; the record hook forms the RS records of the tile's owner
//     (owner 1 + tile / 8, chunks 2 (tile % 8) and 2 (tile % 8) + 1: the owner geometry of the
//     instance, ia_tp7m_oproj_plan.h Owners).
// RS record (the single-request package's format, read by every owner's OWNER): owner o's main IA
// arena at Owners::inbox1_off(epoch, src = rank, chunk, token, rec), rec < 11: words 0..2 = rows 6
// rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs (the lower row in the low half; rec 10:
// rows 60..63, word 2 = 0), word 3 = the slot epoch; st.relaxed.sys 16-B single-copy stores (the
// tag validates the data).
//
// Pair buffer reuse: each (grp, tile) slice is written once per call by its kh = 1 unit and read
// once by its kh = 0 unit after the pair line, so a call has no WAR on it; the next call on the
// slot runs pool >= 3 layers later (ia_m3_abi.h "Launch order"). The pair line and the O-image
// gate are monotonic counters of the call's set B (targets = per-call arrivals x use count).
// Caller (phase_oproj): the unit engine's state (Producer / Consumer ring items, UnitBState /
// UnitCState, the Bars) continues from the PROJ phase of the CTA. The B stages and the bf16 staging
// lie in the op scratch, and the tensor memory columns [0, 304) (the two alternating accumulators
// [0, 128) / [128, 256), a dual pass's two sub-accumulators at + 0 / + 32 of its own, and the
// scale banks) and the compact SFB banks [432, 496) (eight stages x 8 columns) are used: both must
// be free at the CTA's first B stage and first MMA (the phase before OPROJ ends with a CTA
// barrier).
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

// Every call of this instance is one token group, which the default placement puts at most one unit
// per CTA (default_group0_position): a CTA runs at most one OPROJ pass, the call's last unit phase,
// after the ITEM -> OPROJ CTA barrier. (The passes are dual passes inside the pass's own
// accumulator; tp7m_policy::oproj_kh0_chain2 does not select their chains.)
static_assert(tp7m_policy::oproj_groups(tp7m_policy::kNMax) == 1,
              "one OPROJ token group per call: at most one unit "
              "pass per CTA in the OPROJ phase");

struct OprojArgs {
  uint8_t *arena;           // this rank's main IA arena of the slot: counter set B, the O image
  uint8_t *const *owners;   // the eight ranks' main IA arenas (MegaArgs::result_peers): inbox1
  const uint8_t *wo_pages;  // MegaArgs::wo_unit_pages: 56 tiles x 15 unit pages
  float *panel;             // MegaArgs::panel_partial: the pair buffer [kNCap][kH] FP32
  int rank;                 // the RS records' source (1..7)
  int n_tokens, n_requests; // the call's shape (the request table)
  uint32_t epoch;           // the slot epoch after the entry advance: record tags, inbox bank
  uint32_t use;             // the use count of set B after the entry advance: counter targets
  int wo_pages_live;        // the Wo pages whose K columns hold an active head
};
// The Wo pages of the rank whose K columns hold an active head: the 16 main heads and the tail
// arguments' active_heads ta of the kTailMaxHeads tail slots (ia_unit_layout.h: tail head t at K
// 3072 + 192 t, "the inactive tail heads zero" in the Wo table; the O image's inactive slots are
// zero codes, merge_segments_cta). A page past them has zero codes in both operands, so its MMAs
// add exact zeros: ta = 2 leaves page 14 (K 3584 .. 3839 = heads 18, 19) out of the kh = 1 unit,
// ta = 3 / 4 keep all 15 pages.
__device__ __forceinline__ int wo_live_pages(int ta) {
  const int t = ta < 0 ? 0 : (ta > kTailMaxHeads ? kTailMaxHeads : ta);
  return (ug::kOImgMainK + t * ug::kVDim + ug::kPageK - 1) / ug::kPageK;
}
// am: the main panel's arguments (a __grid_constant__ parameter, so that owners points into the
// parameter space).
__device__ __forceinline__ OprojArgs oproj_args(const MegaArgs &am, int n_tokens, int n_requests,
                                                uint32_t epoch, uint32_t use, int ta) {
  return OprojArgs{am.peers[am.rank], am.result_peers, am.wo_unit_pages,
                   am.panel_partial,  am.rank,         n_tokens,
                   n_requests,        epoch,           use,
                   wo_live_pages(ta)};
}

__device__ __forceinline__ uint32_t *o_image_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOImage).word + grp;
}
__device__ __forceinline__ uint32_t *pair_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOprojPair).word + grp;
}

// The unit's weight pages and its pass over the O image. The pair's K split is the policy's
// (tp7m_policy::oproj_kh0_pages_live): kh = 0 pages 0 .. k0 - 1, kh = 1 pages k0 .. L - 1 (L =
// wo_live_pages(ta) = ceil((3072 + 192 ta) / 256), 14 at ta = 2, 15 at ta = 3 / 4).
static_assert(ug::kWoMainPages > tp7m_policy::oproj_kh0_pages(tp7m_policy::kNMin) &&
                  ug::kWoMainPages > tp7m_policy::oproj_kh0_pages(tp7m_policy::kNMax),
              "a kh = 1 unit keeps at least one main page at every ta");
__device__ __forceinline__ ug::UnitPages unit_pages(const OprojUnit &u, int n_tokens,
                                                    int wo_pages_live) {
  const int k0 = tp7m_policy::oproj_kh0_pages_live(n_tokens, wo_pages_live);
  return u.kh == 0 ? ug::UnitPages{u.tile, 0, k0} : ug::UnitPages{u.tile, k0, wo_pages_live - k0};
}
__device__ __forceinline__ const uint8_t *unit_a_pages(const OprojArgs &a, const OprojUnit &u) {
  const ug::UnitPages up = unit_pages(u, a.n_tokens, a.wo_pages_live);
  return a.wo_pages + ug::table_page_off(up.tile, up.page0, ug::kWoPages);
}
__device__ __forceinline__ un::BImage unit_b_image(const OprojArgs &a, const OprojUnit &u) {
  return un::BImage{a.arena + arena::kOImg,
                    a.arena + arena::kOImgSf,
                    kNCap,
                    unit_pages(u, a.n_tokens, a.wo_pages_live).page0,
                    group_tok0(u.grp),
                    group_tokens(a.n_tokens, u.grp)};
}
// A pages issued ahead of a unit's pass (the ring depth or the unit's pages).
__device__ __forceinline__ int unit_prefetch(const OprojArgs &a, const OprojUnit &u) {
  const int np = unit_pages(u, a.n_tokens, a.wo_pages_live).npages;
  // every unit: only kRingSlots - 1 pages ahead of the O-image gate (the next one right after it),
  // so that less traffic runs during the call's last items and segment merges, which the gate waits
  // for (G = 8 and G = 4, kh = 0 and kh = 1)
  const int ahead = kRingSlots - 1;
  return np < ahead ? np : ahead;
}

// ---- producer side (all four producer warps) ----
// One unit: its first unit_prefetch A pages, then the pass (each gate lane gates its B stages on
// the group's O-image word).
__device__ __forceinline__ void produce_unit(const OprojArgs &a, Producer &prod, un::UnitBState &bs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             const OprojUnit &u, uint32_t flag_s) {
  const ug::UnitPages up = unit_pages(u, a.n_tokens, a.wo_pages_live);
  const uint8_t *pages = unit_a_pages(a, u);
  const int pf = unit_prefetch(a, u);
  // (the L2 prefetches of the unit's later pages are issued by consumer warp 5 lane 1:
  // oproj_consume)
  un::produce_a(prod, pages, 0, pf);

  const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
  const uint32_t target = counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use);
  auto gate = [&]() {
    // a pause between two polls (20 ns), fewer loads on the group word's L2 slice while the call's
    // segment merges arrive on it. ia_attn_unit.cuh gate_wait with the CTA's O-image gate flag
    // (flag_s, static shared g_tp7m_gate_flag[1]: read before each poll; set by every gate lane
    // that sees the counter reached)
    un::gate_wait(flag_s, word, target);
  };
  un::produce_pass<tp7m_policy::kUnitCompact>(prod, bs, bars, bstage_s, pages, up.npages, pf,
                                              unit_b_image(a, u), gate);
}
// The CTA's units in the canonical order.
__device__ __forceinline__ void oproj_produce(const OprojArgs &a, Producer &prod,
                                              un::UnitBState &bs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, int cta, uint32_t flag_s) {
  const auto units = cta_units<DefaultPlacement>(a.n_tokens, cta);
#pragma unroll 1
  for (int p = units.first(); units.valid(p); p = units.next(p))
    produce_unit(a, prod, bs, bars, bstage_s, unit_at_position(p), flag_s);
}

// ---- consumer side (all 256 consumer threads) ----
// kh = 0 pre-rounding hook: the pair wait (once per thread), then v += the K-half-1 partial.
// prefetch (the pass_mainloop hook before the accumulator wait, every consumer warp): the pair wait
// and the warp's K-half-1 values of its first chunk (row, tokens tok0 .. tok0 + n - 1) into
// registers, so that they overlap the pass's last MMAs; the hook's chunk then adds them (one
// __fadd_rn(v, partial) per element). The pair wait of the prefetch hook: every
// consumer warp of the kh = 0 CTA with a token in its half-pass chunk (a call of at most 32 tokens
// is one compact pass: warp half h = w >> 2 takes tokens un::half_tok0(h) .. + un::half_tok_n(h) -
// 1, so all eight warps at N = 16 / 24 / 32) waits for the pair line before its partial loads. Two
// poller warps per kh = 0 CTA, consumer warps 5 and 7 (no main-loop role in the pass; each has a
// half-pass chunk at every N of the instance, so both always run this hook), each poll the word
// with one relaxed load in flight, back to back, independently of each other (no fixed offset or
// delay), and read the CTA's pair flag (static shared g_tp7m_pair_flag, zeroed by thread 50 before
// the entry CTA barrier, set once per call: one OPROJ unit per CTA) between two of their loads; a
// poller that sees the word at target makes every lane's fence.acquire.gpu (each lane's acquire of
// the kh = 1 units' releases), __syncwarp, and lane 0 stores the flag (both pollers may store it,
// the same value 1, st.release.cta); a poller that reads the flag set leaves on that
// ld.acquire.cta, which synchronizes with the setting poller's release (after that poller's acquire
// of the pair line). Every lane of the other consumer warps reads the flag with ld.acquire.cta (20
// ns apart) until it is set, so each lane's partial loads follow its own acquire (the causality
// order carries the kh = 1 units' slice stores to every lane). Liveness: each poller waits only for
// the kh = 1 units' releases (which never wait on a kh = 0 unit) or for the other poller's flag
// store, which follows nothing but those releases; the other warps wait only for a poller's flag
// store. Named barrier 10 is unused.
static_assert(tp7m_policy::kNMax <= 32,
              "every call of the instance is one compact pass of at most 32 tokens: the pair "
              "hook runs on the warps of the half-pass chunks");
struct PairAdd {
  const float *slice; // the (grp, tile) slice: [token of the group][kH] at row 128 tile
  const uint32_t *word;
  uint32_t target;
  bool ready;
  int pf_tok0 = -1; // the chunk whose values pv holds (-1: none)
  float pv[32];
  __device__ __forceinline__ void prefetch(int row, int tok0, int n) {
    if (!ready) {
      // consumer warps 5 and 7 poll the pair word and publish it through the CTA's pair flag; the
      // other consumer warps acquire the flag (the comment above PairAdd)
      const uint32_t flag_s = smem_u32(&::m3ia::tp7m::g_tp7m_pair_flag);
      if ((threadIdx.x >> 5) == 5u || (threadIdx.x >> 5) == 7u) {
        // relaxed polls of the pair word back to back (one load in flight, no pause), then this
        // lane's fence.acquire.gpu. Two poller warps, 5 and 7 (neither has a main-loop role in the
        // pass, so both reach this hook first; each has a half-pass chunk at every N of the
        // instance), each polling independently with one load in flight and no pause, so the pair
        // line is sampled about twice as densely without any fixed offset between the two. A poller
        // warp that sees the word at target makes every lane's fence.acquire.gpu and sets the CTA's
        // pair flag (lane 0, st.release.cta; both may set it, the same value 1); a poller warp that
        // finds the flag already set between two of its loads leaves on that ld.acquire.cta instead
        // (every lane its own acquire, as the other warps)
        bool seen = false;
#pragma unroll 1
        for (;;) {
          if (counter_reached(ld_relaxed_gpu(word), target)) {
            seen = true;
            break;
          }
          if (lds_acquire_cta(flag_s) != 0u)
            break;
        }
        if (seen) {
          fence_acquire_gpu();
          __syncwarp();
          if ((threadIdx.x & 31) == 0)
            sts_release_cta(flag_s, 1u);
        }
      } else {
        while (lds_acquire_cta(flag_s) == 0u)
          __nanosleep(20);
      }
      __syncwarp();
      ready = true;
    }

    // The loads carry the evict_first L2 cache policy (each K-half-1 value is read once, by this
    // unit's hook, and is dead after it: its line becomes a first eviction candidate instead of
    // lingering as a normal-priority line); the values are those of a plain ld.global.cg (__ldcg)
    const uint64_t ef = l2_evict_first();
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      float x = 0.f;
      if (i < n)
        asm volatile("ld.global.cg.L2::cache_hint.f32 %0, [%1], %2;"
                     : "=f"(x)
                     : "l"(slice + size_t(tok0 + i) * size_t(kH) + size_t(row)), "l"(ef)
                     : "memory");
      pv[i] = x;
    }
    pf_tok0 = tok0;
  }
  __device__ __forceinline__ void operator()(int row, int tok0, int n, float (&v)[32]) {
    if (tok0 == pf_tok0) {
      // packed add.rn.f32x2 pairs (each element the scalar __fadd_rn bit for bit); the columns at
      // or past n are not stored (stage_bf16_chunk), so adding their unloaded pv values changes
      // nothing that is read
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 s = fadd2_rn(make_float2(v[i], v[i + 1]), make_float2(pv[i], pv[i + 1]));
        v[i] = s.x;
        v[i + 1] = s.y;
      }
      return;
    }
    // No chunk reaches this point. The staged epilogue of every kh = 0 unit of this instance is one
    // compact dual pass (kUnitCompact, ntok <= 32: consume_pass_staged_pre's half-pass branch),
    // which calls this hook once per warp with (half_tok0, half_tok_n), n > 0, after the pass's
    // before-hook prefetched exactly that chunk (consume_unit: prefetch(row, half_tok0, half_tok_n)
    // when n > 0), so tok0 == pf_tok0 above. There is no fallback path here: a broken invariant
    // stops the kernel.
    __trap();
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

// One unit.
__device__ __forceinline__ void consume_unit(const OprojArgs &a, Consumer &cons, un::UnitCState &cs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             uint32_t staging_s, uint32_t tmem, const OprojUnit &u,
                                             int tid, int lane, int warp) {
  const int npages = unit_pages(u, a.n_tokens, a.wo_pages_live).npages, tok0 = group_tok0(u.grp);
  const int ntok = group_tokens(a.n_tokens, u.grp);
  float *slice = a.panel + size_t(tok0) * kH + size_t(u.tile) * un::kTile;
  uint32_t *word = pair_word(a.arena, a.n_requests, u.grp);
  if (u.kh == 1) {
    const un::EpiStoreF32 st{slice, kH};
    un::consume_pass<tp7m_policy::kUnitCompact>(cons, cs, bars, bstage_s, tmem, npages, ntok, st,
                                                lane, warp);
    // every consumer thread's slice stores (and its loads of the accumulator) precede the release
    consumer_sync();
    if (tid == 0)
      red_release_gpu_add(word, 1u);
  } else {
    PairAdd pre{slice, word, counter_target(pair_group_arrivals(), a.use), false};
    const RsRecords rec{a.owners[tile_owner(u.tile)], a.rank, a.epoch, tok0, tile_chunk0(u.tile)};
    un::consume_pass_staged_pre<tp7m_policy::kUnitCompact>(
        cons, cs, bars, bstage_s, tmem, npages, ntok, staging_s, pre, rec, tid, lane, warp,
        [&]() { // the warp's first chunk of its lane quarter's rows (at most 32 tokens, the
                // half-pass chunk un::half_tok0 / half_tok_n of the staged epilogue; group 0:
                // tokens 32 (warp >> 2) .. otherwise)
          if (tp7m_policy::kUnitCompact) { // every call is one compact pass (ntok <= 32)
            const int h = warp >> 2, t0 = un::half_tok0(h, ntok), n = un::half_tok_n(h, ntok);
            if (n > 0)
              pre.prefetch(32 * (warp & 3) + lane, t0, n);
          } else {
            const int t0 = 32 * (warp >> 2);
            if (t0 < ntok)
              pre.prefetch(32 * (warp & 3) + lane, t0, ntok - t0 < 32 ? ntok - t0 : 32);
          }
        }); // the even / odd pages in two sub-accumulators (at most 5 pages each)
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
  for (int p = units.first(); units.valid(p); p = units.next(p)) {
    // The unit's pages that are neither in L2 from the item-time share nor in its ring before the
    // O-image gate go to L2: a kh = 1 unit's pages from its gate-time page (kRingSlots - 1) on at
    // its OPROJ start (kh1_now below), a kh = 0 unit's first refill round (pages kRingSlots .. 2
    // kRingSlots - 1) once the call's first O-image arrival of the unit's group is in (the items' K
    // gathers, whose HBM traffic an earlier prefetch would slow, are over by then). Issued by
    // consumer warp 5 lane 1 (no fence of its own in OPROJ), the arrival-triggered ones after the
    // whole warp's relaxed polls of the group word (no data is read behind them; the arrivals come
    // from the token mergers, which wait on nothing of OPROJ). A kh = 0 unit's second refill round
    // (pages 8 and 9) gets no prefetch at the unit's start (3.6 MB of HBM traffic while the call's
    // last items gather their K blocks): its ring copies, behind the first-arrival prefetch of
    // pages 4 .. 7, read them from the item-time share (every N of the instance). Weights only; the
    // ring copies and their barriers do not depend on the prefetches.
    if (warp == 5) {
      const OprojUnit u = unit_at_position(p);
      {
        const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
        const uint32_t n_arr = o_image_group_arrivals(a.n_tokens, u.grp);
        const uint32_t first = counter_target(n_arr, a.use) - n_arr + 1u;
        // A kh = 1 unit, the pair's critical half, sends its gate-time and post-ring pages to L2 at
        // its OPROJ start, without waiting for the group's first O-image arrival (the item-time
        // share holds its ring prefill pages only, at every N of the instance); kh = 0 units
        // prefetch at the first arrival
        const bool kh1_now = u.kh == 1;
        // At N <= 16 (B = 2) the kh = 0 unit's first refill round (pages kRingSlots .. 2 kRingSlots
        // - 1) goes to L2 from its pair's kh = 1 CTA (the same tile), at the same trigger (the
        // group's first O-image arrival), so that the kh = 0 CTA's bulk-copy queue holds no
        // prefetch when its O-image gate opens (its gate-time B stages and ring copies, the call's
        // critical OPROJ chain, do not queue behind four page prefetches); the kh = 1 CTA, whose
        // unit has half the pages and sends its own pages to L2 at its OPROJ start (kh1_now),
        // issues them after its own. N > 16 (B = 3 / 4): each kh = 0 unit its own pages at the
        // first arrival; a kh = 1 unit its own pages at its OPROJ start.
        const bool pair_pf = a.n_tokens <= 16;
        const auto prefetch_pages = [&](const uint8_t *pages, int j0, int j1) {
#pragma unroll 1
          for (int j = j0; j < j1; ++j)
            asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(
                             pages + size_t(j) * ug::kPageBytes),
                         "r"(uint32_t(ug::kPageBytes)), "l"(l2_evict_first())
                         : "memory");
        };
        const ug::UnitPages up = unit_pages(u, a.n_tokens, a.wo_pages_live);
        const uint8_t *pages = unit_a_pages(a, u);
        if (kh1_now) {
          // kh = 1: its gate-time and post-ring pages (kRingSlots - 1 .. npages - 1; npages = L -
          // k0 = 5 at every ta: 14 - 9, 15 - 10; the item-time share holds its ring prefill pages
          // only) at its OPROJ start
          if (lane == 1)
            prefetch_pages(pages, kRingSlots - 1, up.npages);
          if (pair_pf) { // B = 2: then its pair's kh = 0 pages kRingSlots .. 2 kRingSlots - 1 at
                         // the first arrival
            while (!counter_reached(ld_relaxed_gpu(word), first))
              __nanosleep(32);
            if (lane == 1) {
              const OprojUnit u0{u.grp, u.tile, 0};
              const int np0 = unit_pages(u0, a.n_tokens, a.wo_pages_live).npages;
              prefetch_pages(unit_a_pages(a, u0), kRingSlots,
                             2 * kRingSlots < np0 ? 2 * kRingSlots : np0);
            }
          }
        } else if (!pair_pf) {
          // kh = 0 (kh is 0 or 1: unit_at_position) at N > 16: pages kRingSlots .. 2 kRingSlots - 1
          // at the group's first O-image arrival
          while (!counter_reached(ld_relaxed_gpu(word), first))
            __nanosleep(32);
          if (lane == 1)
            prefetch_pages(pages, kRingSlots,
                           2 * kRingSlots < up.npages ? 2 * kRingSlots : up.npages);
        }
        __syncwarp();
      }
    }
    consume_unit(a, cons, cs, bars, bstage_s, staging_s, tmem, unit_at_position(p), tid, lane,
                 warp);
  }
}

} // namespace tp7m_oproj
} // namespace m3ia
