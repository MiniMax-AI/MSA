#pragma once
// Output projection (OPROJ) of the multi-request TP7 attention (ranks 1..7): the tcgen05 units of
// ia_attn_unit.cuh over the call's O image as whole-K units, and the reduce-scatter (RS) records of
// every token's 7168 output rows into the owners' inboxes.
//
// Operands. A = Wo as unit pages (MegaArgs::wo_unit_pages: 56 tiles x 15 pages over the O image's
// K order, ia_unit_layout.h): pages 0..11 the 16 main heads (K = 3072), pages 12..14 the
// kTailMaxHeads tail head slots, whose columns beyond the rank's active tail heads are zero codes
// (the host packs them so). B = the O image (arena::kOImg / kOImgSf of this rank's main IA arena),
// written by the attention items: one arrival per token on kCntOImage word grp once the token's
// image (all 20 head slots, the inactive tail slots as zero codes with scale 127) is stored.
// Units (ia_tp7m_oproj_plan.h) (grp, tile): one 128-token pass over the tile's active K span
// (unit_kspan: the pages holding the 16 main and the ta active tail heads, 14 / 15 of the 15 pages
// at ta = 2 / 3: 96 + 6 ta K32 steps) as two FP32 tensor core accumulation chains per output row,
// at every N of the instance: acc0 over pages 0..7 (64 K32 steps), acc1 over pages 8..npages - 1
// (32 + 6 ta steps: 44 / 50 at ta = 2 / 3, at most 56), the staged epilogue's v = RN(acc0 + acc1)
// rounded once to bf16 (the whole-range kernel's K halves of 8 + 7 pages and its RN add; no chain
// longer than 64 K32 steps); the staged epilogue below and one arrival on the group's pair word
// (kCntOprojPair, the ABI's 56 per group and call; no unit waits for it); a CTA runs its units in
// the order of cta_order / unit_at_order.
//   producer warps (oproj_produce_solo, the split producer): the first unit_prefetch = min(pages,
//     kASlots) A pages of the CTA's first unit at the end of ITEM (oproj_first_pages); producer
//     warp 8 streams the A pages (their codes only), warp 9 lane 0 gates each unit's B stages on
//     kCntOImage word grp >= tokens of the group x use, followed by the operand fence (generic
//     stores of other CTAs -> bulk copies), and issues them (the token codes only);
//   consumers (consume_pass_sf_preload, the OPROJ scale preload): warps 0..3 preload the unit's
//     scale banks into tensor memory (the pages' weight scale rows and, after their own acquire of
//     the O-image gate, the token scales), the issue warp's MMAs per page, the staged epilogue
//     below.
// RS record (the single-request module's format, read by every owner's OWNER, rank0's in
// indexer_batch_owner.cuh): owner o's main IA arena at arena::inbox1_off(epoch, src = rank, chunk,
// token, rec), rec < 11: words 0..2 = rows 6 rec .. 6 rec + 5 of the 64-row chunk as bf16 pairs
// (the lower row in the low half; rec 10: rows 60..63, word 2 = 0), word 3 = the slot epoch;
// st.relaxed.sys 16-B single-copy stores (the tag validates the data).
//
// The O-image gate and the pair line are monotonic counters of the call's set B (targets =
// per-call arrivals x use count).
// Caller (phase_oproj): the unit engine's state (Producer / Consumer ring items, UnitBState /
// UnitCState, the Bars) continues from the earlier unit phases of the CTA. The B stages and the
// bf16 staging lie in the op scratch: those bytes must be free before the CTA's first B stage (B
// stage 2 lies in ring slot 3); the ITEM phase boundary's CTA barrier frees them. The tensor memory
// columns [0, 128), [128, 368) and [384, 512) (acc0, the units' preloaded SFA / SFB banks, acc1:
// consume_pass_sf_preload) must be free when the CTA's first OPROJ scale store / MMA issues.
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
  int rank;                 // the RS records' source (1..7)
  int n_tokens, n_requests; // the call's shape (the request table)
  uint32_t epoch;           // the slot epoch after the entry advance: record tags, inbox bank
  uint32_t use;             // the use count of set B after the entry advance: counter targets
  int tail_heads;           // the rank's active tail heads (the tail arguments' active_heads)
};
// am: the main panel's arguments (a __grid_constant__ parameter, so that owners points into the
// parameter space).
__device__ __forceinline__ OprojArgs oproj_args(const MegaArgs &am, int n_tokens, int n_requests,
                                                uint32_t epoch, uint32_t use, int tail_heads) {
  return OprojArgs{am.peers[am.rank],
                   am.result_peers,
                   am.wo_unit_pages,
                   am.rank,
                   n_tokens,
                   n_requests,
                   epoch,
                   use,
                   tail_heads};
}

__device__ __forceinline__ uint32_t *o_image_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOImage).word + grp;
}
__device__ __forceinline__ uint32_t *pair_word(uint8_t *arena, int n_requests, int grp) {
  return Counter::at(arena, n_requests, kCntOprojPair).word + grp;
}
// One warp (all lanes): every lane polls the monotonic counter word with ld.acquire.gpu and a 32-ns
// back-off until it reached target (the OPROJ scale preload's O-image gate of a unit's token
// scales).
__device__ __forceinline__ void warp_wait_counter(const uint32_t *word, uint32_t target) {
  // every lane's acquire load (one round trip when the word already reached the target)
  while (!counter_reached(ld_acquire_gpu(word), target))
    __nanosleep(32);
}

// The unit's weight pages and its pass over the O image.
__device__ __forceinline__ ug::UnitPages unit_pages(const OprojUnit &u) { return unit_wo_pages(u); }
__device__ __forceinline__ const uint8_t *unit_a_pages(const OprojArgs &a, const OprojUnit &u) {
  const ug::UnitPages up = unit_pages(u);
  return a.wo_pages + ug::table_page_off(up.tile, up.page0, ug::kWoPages);
}
__device__ __forceinline__ un::BImage unit_b_image(const OprojArgs &a, const OprojUnit &u) {
  return un::BImage{
      a.arena + arena::kOImg, a.arena + arena::kOImgSf, kNCap,
      unit_pages(u).page0,    group_tok0(u.grp),        group_tokens(a.n_tokens, u.grp)};
}
// The K span a whole-K unit multiplies: the O image's K positions 192 h + d of the 16 main heads
// and of the rank's tail_heads active tail head slots; the slots past them hold zero codes in every
// call (the O image's writer, the ITEM epilogue, stores them so; the Wo columns of those slots are
// zero codes as well, ia_unit_layout.h), so their K32 steps add only zero products and are not
// issued: pages = the pages that hold an active K32 step, nk_last = the active K32 steps of the
// last of them.
struct UnitKSpan {
  int npages, nk_last;
};
__device__ __forceinline__ UnitKSpan unit_kspan(const OprojArgs &a, const OprojUnit &u) {
  const int ksteps = (ug::kOImgMainK + a.tail_heads * ug::kVDim) / un::kMmaK; // 96 + 6 ta
  const int npages = (ksteps + un::kKSteps - 1) / un::kKSteps;
  return UnitKSpan{npages, ksteps - un::kKSteps * (npages - 1)};
}
static_assert(ug::kOImgMainK % un::kMmaK == 0 && ug::kVDim % un::kMmaK == 0 &&
                  (ug::kOImgMainK + ug::kTailMaxHeads * ug::kVDim) / un::kMmaK ==
                      un::kKSteps * ug::kWoPages &&
                  ug::kOImgMainK / un::kMmaK >= un::kKSteps * int(kASlots),
              "whole-K units: the active K32 steps of the main heads and 0..4 tail heads span "
              "12..15 pages (at least "
              "the ring's prefetch depth)");
// A pages issued ahead of a unit's pass (the ring depth or the unit's pages).
__device__ __forceinline__ int unit_prefetch(const OprojUnit &u) {
  const int np = unit_pages(u).npages;
  return np < int(kASlots) ? np : int(kASlots);
}

// ---- producer side (all four producer warps) ----
// The layer kernel's OPROJ producer, the split producer: producer warp 8 streams every A page of
// the CTA's units through the ring (Producer::page_solo: ptid 0 makes three of a slot's four
// full-barrier arrivals, one with its expect_tx), producer warp 9 lane 0 (ptid 32, the B lane)
// gates each unit on its group's O-image word and issues the unit's B stages (the token codes only:
// issue_b with_sf = false; the scales come from the OPROJ scale preload) in page order, each once
// the MMAs of the stage's previous page completed (issue_b waits the commit on mma[stage]); a B
// stage completes on the ring's full barrier (the B lane's arrive.expect_tx is the slot's fourth
// arrival). The other producer threads only advance the ring and B-stage counts (warps 10, 11 and
// the other lanes of warp 9 issue nothing). The A stream does not wait behind the B lane's gate and
// B-stage waits. Each stream waits only for the MMAs of earlier pages (their commits on mma[slot],
// Producer::mma_s / issue_b), whose operands were issued before, so no wait closes a cycle; the
// gate depends on the items alone. first_prefetched: A pages of the first unit issued at the end of
// ITEM (oproj_first_pages, all four producer warps, Producer::page). Every unit's pages are issued
// as their ring slots free (no pacing of the A pages).
__device__ __forceinline__ void oproj_produce_solo(const OprojArgs &a, Producer &prod,
                                                   un::UnitBState &bs, const un::BarAddrs &bars,
                                                   uint32_t bstage_s, uint32_t order,
                                                   int first_prefetched) {
  const auto units =
      cta_order_of(a.n_tokens, order); // the list of the CTA's ITEM finish rank (cta_order)
  int pre = first_prefetched;
#pragma unroll 1
  for (int k = 0;; ++k) {
    const int p = units.pos(k);
    if (!units.valid(p))
      break;
    const OprojUnit u = unit_at_order(a.n_tokens, p);
    const UnitKSpan ks =
        unit_kspan(a, u); // the unit's pages that hold an active K32 step (the consumers' count)
    if (prod.ptid < 32) {
      const uint8_t *pages = unit_a_pages(a, u);
#pragma unroll 1
      for (int j = pre; j < ks.npages; ++j) {
        // the codes only (the MMAs take the page's scales from the unit's preloaded banks); when
        // the last page's active K32 steps lie in its first K block: that block alone
        prod.page_solo(pages + size_t(j) * un::kPageBytes,
                       j == ks.npages - 1 && ks.nk_last <= 4 ? un::kKblkBytes : un::kPageCodes);
      }
    } else {
      prod.skip_pages(ks.npages - pre);
    }
    if (prod.ptid == 32) {
      const uint32_t *word = o_image_word(a.arena, a.n_requests, u.grp);
      const uint32_t target = counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use);
      while (!counter_reached(ld_relaxed_gpu(word), target)) // (polled back to back)
        ;
      un::operand_fence(); // acquire, then the async proxy fence: the image rows (other CTAs'
                           // generic stores) before the copies
      const un::BImage img = unit_b_image(a, u);
#pragma unroll 1
      for (int i = 0; i < ks.npages; ++i)
        un::issue_b(bars, bstage_s, bs, img, i, false, i == ks.npages - 1 && ks.nk_last <= 4,
                    prod.ring.full_s); // codes only, completing on the ring's full barrier
    } else {
      bs.bitem += uint32_t(ks.npages);
    }
    pre = 0;
  }
}
// ---- consumer side (all 256 consumer threads) ----
// The record hook of the staged epilogue: the RS records of up to 64 tokens of the pass from the
// bf16 staging image [token][128 rows] (token t at + 256 t, row r at + 2 r); lane q < 22 of warp w
// stores record q (chunk chunk0 + q / 11, rec q % 11) of tokens w, w + 8, ... (a token's 22 records
// are 352 contiguous bytes of the owner's inbox).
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

// The OPROJ scale preload of a whole-K unit: the scale-feed warps 0..3 write every page's scale
// banks of the unit into tensor memory ahead of its MMAs, straight from global memory, so that no
// per-page scale copy (out of the ring slot and the B stage once both landed) lies on the copy ->
// MMAs -> slot release -> refill cycle that sets the page rate. Page j's SFA bank (eight columns:
// two groups of four K32 blocks) at kSfPreloadCol0 + 16 j, its SFB bank at kSfPreloadCol0 + 16 j +
// 8 (columns [128, 368) for 15 pages: above acc0 [0, 128) and below acc1 [384, 512), free in
// OPROJ: the ITEM columns, drained at the ITEM phase boundary). SFA = the page's weight scale rows
// (inputs of the call; lane quarter q needs only column 4 h + q, rows 32 q + lane, so its lanes
// write their own row's word h to the group's four columns); SFB = the O image's token scales of
// the unit's group (other CTAs' generic stores: read with ld.global.cg after every lane's acquire
// of the group's O-image word, warp_wait_counter), token group g in column 4 h + g of every quarter
// (the unit engine's scale-bank layout). Four batches of kSfPreloadBatch pages, each completing one
// phase of g_tp7m_osp[b] (count 4: lane 0 of warps 0..3 after tcgen05.wait::st and the
// before-fence) per unit; the issue warp waits batch b (parity = the unit's ordinal among the CTA's
// OPROJ units & 1) before page kSfPreloadBatch b. Reuse: warps 0..3 write unit k + 1's banks after
// their epilogue of unit k, which waited its acc_full (every MMA of unit k completed), so a bank is
// never rewritten under an MMA that reads it and a batch barrier is never two phases ahead of the
// issue warp's wait. The B stages carry the token codes only (issue_b with_sf = false), the A pages
// their codes only (oproj_produce_solo, oproj_first_pages).
constexpr uint32_t kSfPreloadCol0 = 128u;
constexpr int kSfPreloadBatch = 4, kSfPreloadBatches = 4;
static_assert(kSfPreloadCol0 >= un::kTmemAcc + uint32_t(un::kNPass) &&
                  kSfPreloadCol0 + 16u * uint32_t(kSfPreloadBatch * kSfPreloadBatches) <=
                      uint32_t(attn::kTcTmemCols) &&
                  kSfPreloadCol0 % 4u == 0u,
              "scale preload banks: above the accumulator, four-column aligned, in the allocation");
// The unit's two FP32 accumulators: pages 0 .. kWoHalfPages0 - 1 (K32 steps 0..63) into acc0 =
// un::kTmemAcc [0, 128); pages kWoHalfPages0 .. npages - 1 (K32 steps 64 .. 96 + 6 ta - 1: 32..56
// steps) into acc1 at kOprojAcc1Col = 384, the end of the 16 preload bank slots [128, 384) (15
// pages used: [128, 368)), columns [384, 512) (ITEM's M64 O^T buffers up to 480 and the unused
// [480, 512), free in OPROJ once ITEM drained at its phase boundary). No chain is longer than 64
// K32 steps; the staged epilogue forms RN(acc0 + acc1) per element before the one bf16 rounding
// (the whole-range kernel's two K halves, 8 + 7 pages, and its order).
constexpr uint32_t kOprojAcc1Col =
    kSfPreloadCol0 + 16u * uint32_t(kSfPreloadBatch * kSfPreloadBatches); // 384
static_assert(kOprojAcc1Col % 128u == 0u &&
                  kOprojAcc1Col + uint32_t(un::kNPass) <= uint32_t(attn::kTcTmemCols) &&
                  ug::kWoHalfPages0 * un::kKSteps <= 64 &&
                  (ug::kWoPages - ug::kWoHalfPages0) * un::kKSteps <= 64 &&
                  ug::kOImgMainK / un::kMmaK > un::kKSteps * ug::kWoHalfPages0,
              "two accumulators of at most 64 K32 steps each, acc1 above the preload banks inside "
              "the allocation; every unit's active span reaches acc1 (12..15 pages)");
__device__ __forceinline__ uint32_t sf_preload_sfa_col(int j) {
  return kSfPreloadCol0 + 16u * uint32_t(j);
}
__device__ __forceinline__ uint32_t sf_preload_sfb_col(int j) {
  return kSfPreloadCol0 + 16u * uint32_t(j) + 8u;
}
// All 256 consumer threads: one whole-K unit pass with the scale preload into acc0 / acc1, then the
// staged epilogue (bf16 rounding of RN(acc0 + acc1), the RS records, in rounds of 32 tokens).
template <class Rec>
__device__ __forceinline__ void
consume_pass_sf_preload(Consumer &cons, un::UnitCState &cs, const un::BarAddrs &bars,
                        uint32_t bstage_s, uint32_t tmem, int npages, int ntok, int nk_last,
                        uint32_t staging_s, const Rec &rec, const uint8_t *pages,
                        const un::BImage &img, const uint32_t *gate_word, uint32_t gate_target,
                        uint32_t preload_s, uint32_t kpar, int tid, int lane, int warp) {
  using G = un::BGeo;
  const uint32_t item0 = cons.item, bitem0 = cs.bitem;
  const uint32_t pass = cs.pass, accb = pass & 1u, acc_par = (pass >> 1) & 1u;
  if (warp < 4) {
    const uint32_t quarter = uint32_t(warp * 32) << 16;
    const int arow = 32 * warp + lane; // this lane quarter's weight row
#pragma unroll 1
    for (int b = 0; b < kSfPreloadBatches; ++b) {
      uint2 sa[kSfPreloadBatch], sb[kSfPreloadBatch][4];
#pragma unroll
      for (int i = 0; i < kSfPreloadBatch; ++i) {
        const int j = kSfPreloadBatch * b + i;
        if (j < npages)
          sa[i] = __ldg(reinterpret_cast<const uint2 *>(pages + size_t(j) * un::kPageBytes +
                                                        un::kPageSfOff + size_t(arow) * 8u));
      }
      if (b ==
          0) // the group's O image (its token scales) is complete: every lane acquires the word
        warp_wait_counter(gate_word, gate_target);
#pragma unroll
      for (int i = 0; i < kSfPreloadBatch; ++i) {
        const int j = kSfPreloadBatch * b + i;
        if (j < npages) {
          const uint2 *src = reinterpret_cast<const uint2 *>(
              img.sf +
              (size_t(img.kpage0 + j) * size_t(img.ncap) + size_t(img.tok0) + size_t(lane)) * 8u);
#pragma unroll
          for (int g = 0; g < 4; ++g)
            sb[i][g] = __ldcg(src + 32 * g);
        }
      }
#pragma unroll
      for (int i = 0; i < kSfPreloadBatch; ++i) {
        const int j = kSfPreloadBatch * b + i;
        if (j < npages) {
          const uint32_t va[8] = {sa[i].x, sa[i].x, sa[i].x, sa[i].x,
                                  sa[i].y, sa[i].y, sa[i].y, sa[i].y};
          const uint32_t vb[8] = {sb[i][0].x, sb[i][1].x, sb[i][2].x, sb[i][3].x,
                                  sb[i][0].y, sb[i][1].y, sb[i][2].y, sb[i][3].y};
          attn::tmem_st_x8(tmem + quarter + sf_preload_sfa_col(j), va);
          attn::tmem_st_x8(tmem + quarter + sf_preload_sfb_col(j), vb);
        }
      }
      attn::tc_st_wait();
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(preload_s + 8u * uint32_t(b));
    }
  } else if (warp == 4) {
    // the MMAs (acc0 for pages 0..7, acc1 for pages 8..npages - 1, each overwritten by its first
    // page: the first MMA waits until every consumer warp read both accumulators of the previous
    // pass out, acc_free of pass - 1): one elected lane waits and issues the unit's MMAs and their
    // commits (the other 31 lanes wait at the __syncwarp below)
    if (un::unit_elect_one()) {
      if (pass > 0u)
        mbar_wait(bars.acc_free((pass - 1u) & 1u), ((pass - 1u) >> 1) & 1u);
      attn::tc_fence_after();
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = ring_slot(item);
        const uint32_t bitem = bitem0 + uint32_t(j), stage = G::stage_of(bitem);
        if (j % kSfPreloadBatch == 0)
          mbar_wait(preload_s + 8u * uint32_t(j / kSfPreloadBatch), kpar);
        // the page's A codes and its B stage both complete on the ring's full barrier
        // (issue_b, page_solo / page)
        mbar_wait(cons.ring.full_s + slot * 8u, ring_phase(item));
        attn::tc_fence_after();
        const bool acc1 = j >= ug::kWoHalfPages0;
        un::issue_page_w(tmem, cons.ring.ring_s + slot * kRingSlotBytes, G::codes(bstage_s, stage),
                         tmem + sf_preload_sfa_col(j), tmem + sf_preload_sfb_col(j),
                         j == 0 || j == ug::kWoHalfPages0, un::mma_n(ntok),
                         acc1 ? kOprojAcc1Col : un::kTmemAcc,
                         j == npages - 1 ? nk_last : un::kKSteps);
        attn::tc_commit(bars.mma(slot));
      }
      attn::tc_commit(bars.acc_full(accb));
    }
    __syncwarp();
  }
  // no consumer warp waits the per-page commits on mma[slot]: their waiters are the producers and
  // the B lane (Producer::mma_s, issue_b), and a parity observer three pages behind could alias a
  // slot's parity. Every MMA of the unit is covered by the acc_full wait below, which every
  // consumer warp makes; ph steps the slots' parities over the unit's pages
  uint32_t ph = cs.ph;
#pragma unroll 1
  for (int j = 0; j < npages; ++j)
    ph ^= 1u << (ring_slot(item0 + uint32_t(j)));
  attn::tc_bar_wait(bars.acc_full(accb), acc_par);
  attn::tc_fence_after();
  cons.item = item0 + uint32_t(npages);
  cs.bitem = bitem0 + uint32_t(npages);
  cs.pass = pass + 1u;
  cs.ph = ph;
  // the staged epilogue with the RS records in rounds of 32 tokens: round r stages tokens 32 r ..
  // 32 r + 31 of staging group r >> 1 (all eight warps, warp w of lane quarter w & 3 the tokens 32
  // r + 16 (w >> 2) .. + 15) and publishes them after a consumer barrier (one barrier per round,
  // one more after the unit's last round), so a unit's records leave in rounds of 32 tokens
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::kTmemAcc,
                 acc1_s = acc_s - un::kTmemAcc + kOprojAcc1Col;
  const int row = 32 * (warp & 3) + lane;
#pragma unroll 1
  for (int r = 0; 32 * r < ntok; ++r) {
    const int g = r >> 1, tok0 = 32 * r;
    { // every warp stages 16 of the round's tokens: warps w and w + 4 share lane quarter w & 3,
      // warp w + 4 takes tokens tok0 + 16 .. tok0 + 31
      const int t16 = tok0 + 16 * (warp >> 2);
      float v[16], v1[16];
      attn::tmem_ld_x16(acc_s + uint32_t(t16), v);
      attn::tmem_ld_x16(acc1_s + uint32_t(t16), v1);
      attn::tc_ld_wait();
      // after the unit's last accumulator read of this warp (its last round): the warp's acc_free
      // arrival (fence before, __syncwarp, lane 0), so that the CTA's next unit's MMAs (which wait
      // acc_free) overlap this round's staging and RS records; one arrival per warp and unit (count
      // 8)
      if (32 * (r + 1) >= ntok) // warp-uniform
        un::pass_acc_release(bars, accb, lane);
      const uint32_t dst = staging_s +
                           uint32_t(t16 - g * int(un::kStageGroup)) * (uint32_t(un::kTile) * 2u) +
                           uint32_t(row) * 2u;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        // RN(acc0 + acc1) of two tokens per add.rn.f32x2 (each the scalar __fadd_rn), then bf16
        const uint64_t s2 = fx2_add(fx2(v[i], v[i + 1]), fx2(v1[i], v1[i + 1]));
        const uint32_t b2 = pack_bf16x2(fx2_lo(s2), fx2_hi(s2));
        if (t16 + i < ntok)
          asm volatile(
              "st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(un::kTile) * 2u)),
              "h"(uint16_t(b2 & 0xffffu))
              : "memory");
        if (t16 + i + 1 < ntok)
          asm volatile(
              "st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i + 1) * (uint32_t(un::kTile) * 2u)),
              "h"(uint16_t(b2 >> 16))
              : "memory");
      }
    }
    consumer_sync();
    rec(tok0, min(32, ntok - tok0),
        staging_s + uint32_t(tok0 - g * int(un::kStageGroup)) * (uint32_t(un::kTile) * 2u), tid);
    // round r's staging positions (32 (r & 1) .. + 31) are rewritten only by round r + 2's
    // stores, which follow round r + 1's consumer barrier in program order, and every consumer
    // thread arrives there after its records of round r (bar.sync orders the CTA's shared memory
    // accesses): no barrier between two rounds, so each warp loads and stages its part of the next
    // round while this round's records leave. The last round's barrier frees the staging for the
    // CTA's next unit.
    if (32 * (r + 1) >= ntok) // warp-uniform
      consumer_sync();
  }
  // acc_free: arrived in the last round above, after the warp's last accumulator load
}

// One unit: the whole K of the tile, the staged epilogue (bf16 rounding of the FP32 sum, the RS
// records), then the unit's one arrival on the group's pair word (the ABI's count; nobody waits for
// it); the pages and the last page's K32 steps of the active K span (unit_kspan: the producer
// streams the same pages).
__device__ __forceinline__ void consume_unit(const OprojArgs &a, Consumer &cons, un::UnitCState &cs,
                                             const un::BarAddrs &bars, uint32_t bstage_s,
                                             uint32_t staging_s, uint32_t tmem, const OprojUnit &u,
                                             int tid, int lane, int warp, uint32_t preload_s,
                                             uint32_t kpar) {
  const int tok0 = group_tok0(u.grp);
  const int ntok = group_tokens(a.n_tokens, u.grp);
  uint32_t *word = pair_word(a.arena, a.n_requests, u.grp);
  const RsRecords rec{a.owners[tile_owner(u.tile)], a.rank, a.epoch, tok0, tile_chunk0(u.tile)};
  const UnitKSpan ks = unit_kspan(a, u);
  // the OPROJ scale preload: the unit's scale banks written by warps 0..3 (consume_pass_sf_preload)
  consume_pass_sf_preload(cons, cs, bars, bstage_s, tmem, ks.npages, ntok, ks.nk_last, staging_s,
                          rec, unit_a_pages(a, u), unit_b_image(a, u),
                          o_image_word(a.arena, a.n_requests, u.grp),
                          counter_target(o_image_group_arrivals(a.n_tokens, u.grp), a.use),
                          preload_s, kpar, tid, lane, warp);
  if (tid == kConsumerThreads - 32)
    red_release_gpu_add(word, 1u);
}
// The CTA's units in the order of its list (order, as the producers'). The CTA's last unit ends
// with a consumer barrier after every TMEM load and staging read of the phase (the staged
// epilogue's), so the caller may reuse the op scratch and the tensor memory columns once this
// returns.
__device__ __forceinline__ void oproj_consume(const OprojArgs &a, Consumer &cons,
                                              un::UnitCState &cs, const un::BarAddrs &bars,
                                              uint32_t bstage_s, uint32_t staging_s, uint32_t tmem,
                                              uint32_t order, int tid, int lane, int warp,
                                              uint32_t preload_s) {
  const auto units =
      cta_order_of(a.n_tokens, order); // the producers' list (cta_order of the ITEM finish rank)
#pragma unroll 1
  for (int k = 0;; ++k) {
    const int p = units.pos(k);
    if (!units.valid(p))
      break;
    consume_unit(a, cons, cs, bars, bstage_s, staging_s, tmem, unit_at_order(a.n_tokens, p), tid,
                 lane, warp, preload_s, uint32_t(k) & 1u);
  }
}

} // namespace tp7m_oproj
} // namespace m3ia
