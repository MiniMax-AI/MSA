#pragma once
// PROJ phase of the layer kernel (ranks 1..7): the Q / K projections of the call's tokens as
// tcgen05 units (ia_attn_unit.cuh) over the xq image, FP32 partial sums per K split into the PROJ
// partial blocks (ia_tp7m_regions.h), one release arrival per (unit, pass) on the pass's
// kCntProjUnit line, word = head. Units (ia_tp7m_policy.h placement):
//   main  u < 136: tile u / 4 of the main table (MegaArgs::qk_unit_pages of the main arguments:
//         tiles 2 h, 2 h + 1 = Q head h < 16, tiles 32, 33 = the K head), K split u % 4 = pages 7
//         (u % 4) .. + 6; partial at the main arena qk_part_unit_off(tok, tile / 2, u % 4, tile %
//         2), arrival on the main arena (8 per head and pass);
//   tail  tu < 28 ta (ta = the tail arguments' active_heads): tile tu / 14 of the tail table (tiles
//         2 t, 2 t + 1 = tail head t), K split tu % 14 = pages 2 (tu % 14), + 1; partial at the
//         tail arena qk_part_tail_off(tok, tile / 2, tu % 14, tile % 2), arrival on the tail arena
//         (28 per head and pass).
// K partition (the same at every N = 136 .. 256, G = 1, on the wide and the big passes): the 28
// pages of 256 K (8 K32 steps per page) as 4 main K splits of 7 pages, a chain of 56 K32 steps, and
// 14 tail K splits of 2 pages, a chain of 16 K32 steps; each chain accumulates in one FP32 TMEM
// accumulator (no promotion), stored as the split's FP32 partial; QKFIN sums a value's 4 / 14
// partials in split order in FP32 and rounds once to BF16 (ia_tp7m_qkfin.cuh).
// Passes (this segment's calls, N = 136 .. 256): N = 136 / 144 (wide call, un::wide_call) runs ONE
// wide pass per unit through the ring (phase_proj, "wide"), 144 < N <= 256 ONE big pass per unit
// on its own pipeline (proj::big, phase_proj_big); either makes, after its single epilogue, the
// arrivals of both 128-token passes (lines kCntProjUnit + 0 and + 1, word head), so every line gets
// proj_unit_arrivals per pass and call. A CTA runs its main unit and then its tail units; producers
// and consumers walk the same list. The B gate: the X-ready line (one of the replicas, by CTA) >= 2
// N x use, then the operand fence (the image was stored by other CTAs' generic stores). The first A
// pages of the CTA's first unit are issued during NORM (weights only: the wide path's ring slots,
// the big path's own A slots). Register epilogue: each consumer thread stores its rows, a consumer
// barrier, then the release arrivals by kReleaseTid (lane 0 of consumer warp 7), on the big passes
// for every unit except the dual pass's last one (N = 152 .. 192: its releases by producer thread
// ptid 32 after its bar.sync on kBarProjDone, proj_end); the consumers then arrive on kBarProjDone
// and go to QKFIN without a CTA barrier (proj_end); the wide pass's last unit's release is
// kEntryThread's proj_release_last_w after the CTA barrier. Accumulators: one per CTA at N = 200 ..
// 256 (phase_proj_big); two at N = 152 .. 192 (phase_proj_big_dual) and on the wide pass's CTAs
// with two units (wide_mma_dual / wide_consume_dual), where a CTA's next unit's MMAs run during the
// previous unit's epilogue (the CTA's odd units at TMEM column 320). With one accumulator
// (phase_proj_big) the next unit's first pages are pre-fed before the epilogue and the accumulator
// is released right after the epilogue's last TMEM loads, so the next unit's MMAs run during the
// epilogue's global stores.
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_norm.cuh" // norm::kNormSmemEnd (the big prefetch lies above the NORM stash)

namespace m3ia {
namespace tp7m {

// the consumer thread that makes a unit's release arrivals: lane 0 of consumer warp 7
constexpr int kReleaseTid = 7 * 32;
static_assert(kReleaseTid < kConsumerThreads, "a consumer thread");
namespace proj {

namespace un = attn::unit;
namespace ug = unit_geom;
namespace pol = tp7m_policy;

static_assert(
    pol::kProjTailKSplits == ug::kQkTailKSplits && pol::kProjMainUnits == ug::kQkMainUnits &&
        ug::kQkMainTiles == 2 * (kMaxHeads + 1) && ug::kQkTailTiles == 2 * kTailMaxHeads &&
        arena::kQkPartTok % 4 == 0 && kCntProjUnitLines * ug::kPassTokens == kNCap,
    "PROJ tables: two tiles per head (main: 16 Q heads + the K head), one counter line per pass");

// The CTA's units of every pass: its main unit (-1: none), then the tail units tail0 .. tail0 +
// tail_n - 1.
struct CtaUnits {
  int main;
  int tail0, tail_n;
  __device__ __forceinline__ int count() const { return (main >= 0 ? 1 : 0) + tail_n; }
};
// per_cta = pol::proj_tail_per_cta(N) (2 for N <= 144, 3 above): the same list for a CTA wherever
// it is formed (the NORM-time prefetch, the big pass's prefetch, phase_proj), every unit on exactly
// one CTA.
__device__ __forceinline__ CtaUnits cta_units(int cta, int ta, int n_tokens) {
  const int tail_units = ug::qk_tail_units(ta);
  const int per_cta = pol::proj_tail_per_cta(n_tokens),
            on_tail = pol::proj_tail_on_tail_ctas(n_tokens);
  CtaUnits u{-1, 0, 0};
  if (cta < pol::kProjMainUnits) {
    u.main = cta;
    // overflow tail unit tu on CTA kProjTailCta0 - 1 - (tu - on_tail) (policy proj_tail_cta(tu, N))
    const int tu = on_tail + (pol::kProjTailCta0 - 1 - cta);
    if (tu < tail_units) {
      u.tail0 = tu;
      u.tail_n = 1;
    }
  } else {
    const int t0 = (cta - pol::kProjTailCta0) * per_cta;
    const int n = tail_units - t0;
    u.tail0 = t0;
    u.tail_n = n < 0 ? 0 : (n > per_cta ? per_cta : n);
  }
  return u;
}

// Unit i of the CTA's list in pass `pass`: its pages, the partial block of the pass's first token
// and its counter word.
struct Unit {
  const uint8_t *pages;
  int page0, npages;
  float *out;     // (pass token 0, head, K split, half, row 0) of the unit's arena
  uint32_t *word; // the (pass, head) word of the unit's arena
};
template <class Ctx_>
__device__ __forceinline__ Unit unit_at(const Ctx_ &c, const CtaUnits &cu, int i, int pass) {
  const int tok0 = pass * ug::kPassTokens, b = c.shape.n_requests;
  if (cu.main >= 0 && i == 0) {
    const ug::UnitPages up = ug::qk_main_unit(cu.main);
    const int head = up.tile / 2, half = up.tile % 2, ks = cu.main % ug::kQkMainKSplits;
    return Unit{c.ix->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
                up.npages,
                reinterpret_cast<float *>(c.arena + arena::qk_part_unit_off(tok0, head, ks, half)),
                Counter::at(c.arena, b, kCntProjUnit + pass).word + head};
  }
  const int tu = cu.tail0 + i - (cu.main >= 0 ? 1 : 0);
  const ug::UnitPages up = ug::qk_tail_unit(tu);
  const int head = up.tile / 2, half = up.tile % 2, ks = tu % ug::kQkTailKSplits;
  return Unit{
      c.ir->qk_unit_pages + ug::table_page_off(up.tile, up.page0, ug::kQkPages), up.page0,
      up.npages,
      reinterpret_cast<float *>(c.tail_arena + arena::qk_part_tail_off(tok0, head, ks, half)),
      Counter::at(c.tail_arena, b, kCntProjUnit + pass).word + head};
}

// ---- big wide PROJ pass: kWRows < N <= 256 (B = 19 .. 32) ----
// Every unit runs ONE pass over the call's N tokens (as the wide pass of N <= 144,
// ia_attn_unit.cuh): ONE MMA per K32 step over all N tokens, M128 x N mma_n(N) (the B rows N ..
// mma_n(N) - 1 are the stage's unwritten padding rows, their accumulator columns are never stored),
// accumulator columns [0, mma_n(N)), accumulator column = token; eight MMAs per weight page (four
// per K block, phase_proj_big's MMA warp below), so each weight page is streamed once instead of
// once per 128-token pass. A B stage of N token rows does not fit beside the four 33,792-B ring
// slots, so this phase repartitions the CTA's whole dynamic shared memory (op scratch and ring,
// both free after the NORM boundary and until the PROJ boundary) and runs its own pipeline with its
// own mbarriers (it touches neither the ring nor the unit engine's barriers or counts, which OPROJ
// then starts from their initial state):
//   [0, 2 S)              two B stages (S = 2 kpitch; kpitch = 128 mma_n(N); codes only):
//                         [kblk 2][row mma_n(N)][128 B], rows N .. mma_n(N) - 1 of each K block
//                           never written (the MMA's B rows past N read them, so its unstored
//                           columns read this stage's own padding, never the next K block's or A
//                           slot 0's bytes under a copy) (each K block 1 KiB aligned: the image's
//                           pre-swizzled rows keep their 128-B swizzle phase);
//                         K block q of stage st is B sub-stage 2 st + q (kpitch bytes at (2 st + q)
//                           kpitch), with its own full / empty barriers: released and refilled per
//                           K block;
//   [2 S, 2 S + na P) na = 3..4 A slots of one weight page's codes each (P = 32,768 B, 1 KiB
//                         aligned; the page's scale rows stay in global memory);
//   26 mbarriers in static shared memory (g_tp7m_big_bars): afull[4] amma[4] bfull[4] bempty[4]
//                         sfa[4] sfb[2] acc_full acc_free acc_full1 acc_free1 (big::k* below).
// Roles: producer ptid 0 issues the A pages of the CTA's units in order (no gate: weights), ptid 32
// the B sub-stages after the X-ready gate and the operand fence; consumer warps 0..3 feed the scale
// factors from global memory (SFA bank per A slot: the page's row scales, L2-prefetched in NORM;
// the merged SFB bank per B stage: the image's token scales, after each feed lane's acquire of the
// X-ready word; TMEM [256, 320)); producer warp 10 the MMAs of each page and the commits: one per K
// block on its sub-stage's bempty and one per page on the A slot's amma (no retire lane), one per
// unit on acc_full after the unit's acc_free wait; then all 256 consumer threads run the epilogue
// of the unit (FP32 partials of all N tokens) and release the accumulator (right after their last
// TMEM loads of the unit, before their last global stores; the feed warps pre-feed the next unit's
// first kPreFeed pages before the epilogue); lane 0 of consumer warp 7 (kReleaseTid) makes the
// unit's arrivals on the PROJ lines of both passes; producer warp 11 (no role in the pass) makes
// the CTA's early item plans meanwhile (item_plan_early_big), and the MMA warp sets
// g_tp7m_proj_issued after its last MMA issue (ends those polls). Every parity derives from the
// page / unit counts of the phase; an A refill waits for the amma commit of the slot's previous
// page, a B sub-stage refill for the bempty commit of its previous K block, the scale feed for the
// commits of the banks' previous pages, the first MMA of a unit for the accumulator release of the
// previous unit (no cycle: each wait depends only on earlier pages / units). Before the phase
// invalidates its barriers, kEntryThread (warp 11 lane 0) waits the last phase of every amma /
// bempty barrier (every commit completed).
namespace big {
constexpr int kNMax = 256;
// B sub-stages: each B stage's two K blocks are released and refilled one by one (sub-stage 2 st +
// q = K block q of stage st, at the stage's bytes), so three of the four K blocks can be in
// flight while the MMAs read the fourth. Barriers: afull[4] (1 + tx), amma[4] (1: tcgen05.commit
// after the page's MMAs; the A slot's and its SFA bank's release), bfull[4] / bempty[4] per
// sub-stage (1 + tx / 1: tcgen05.commit after the K block's MMAs; the sub-stage's and its SFB
// columns' release), sfa[4], sfb[2] (4: the feed warps), acc_full, acc_free.
constexpr int kNSub = 4;
enum : int {
  kAFull = 0,
  kAMma = 4,
  kBFull = 8,
  kBEmpty = 12,
  kSfa = 16,
  kSfb = 20,
  kAccFull = 22,
  kAccFree = 23,
  kAccFull1 = 24,
  kAccFree1 = 25,
  kBars = 26
};
// Dual accumulators (mma_n(N) <= 192, i.e. N = 152 .. 192): the CTA's unit i accumulates in
// accumulator i & 1 (TMEM [0, mma_n(N)) or [kAcc1, kAcc1 + mma_n(N)) = [320, 512), past the scale
// banks [256, 320)), each with its own acc_full / acc_free pair (kAccFull / kAccFree, kAccFull1 /
// kAccFree1), so the MMA warp issues unit i + 1 while the consumers run unit i's epilogue (it waits
// only for the release of unit i - 1, the other use of unit i + 1's accumulator); the feed warps
// pre-feed unit i + 1's first kPreFeed pages before unit i's epilogue. Above N = 192 the two
// accumulators do not fit beside the scale banks: one accumulator (dual(n) false: every unit uses
// accumulator 0 and the barrier pair kAccFull / kAccFree, unit i waiting for the release of unit
// i - 1); there phase_proj_big pre-feeds unit i + 1's first kPreFeed pages before unit i's epilogue
// too and releases the accumulator after the epilogue's last TMEM loads (before its last global
// stores).
constexpr uint32_t kAcc1 = 320;
constexpr int kPreFeed = 2;
__device__ __forceinline__ bool dual(int n) { return un::mma_n(n) <= 192; }
static_assert(
    kAcc1 >= un::kTmemSfbW + 2u * un::kTmemSfBank && kAcc1 + 192u <= kTmemCols && kAcc1 % 32u == 0u,
    "the second accumulator lies past the scale banks and fits the 512 TMEM columns for N <= 192");
// The stages hold E4M3 codes only: an A slot the page's 32,768 code bytes (its 1,024 scale bytes
// stay in the unit page in global memory), a B stage the two K blocks of the N token rows (the
// token scales stay in the image's scale region); the scale feed (consumer warps 0..3) reads both
// scale sets from global memory into their TMEM banks. The phase's mbarriers are static shared
// memory (g_tp7m_big_bars). So more weight pages are in flight: N = 256: S = 65,536, three A slots;
// N = 192: S = 49,152, four; N = 152 .. 176: four.
struct Layout {
  uint32_t kpitch, stage, a0;
  uint32_t na;
};
__device__ __forceinline__ Layout layout(int n) {
  Layout l;
  l.kpitch = uint32_t(un::mma_n(n)) * 128u; // the MMA's N rows: see the layout above
  l.stage = 2u * l.kpitch;                  // mma_n is a multiple of 16: 2 KiB aligned
  l.a0 = 2u * l.stage;
  const uint32_t na = (kDynamicSmemBytes - l.a0) / un::kPageCodes;
  l.na = na > 4u ? 4u : na;
  return l;
}
static_assert(
    2u * (2u * 128u * 256u) + 3u * un::kPageCodes <= kDynamicSmemBytes &&
        2u * (2u * 128u * 192u) + 4u * un::kPageCodes <= kDynamicSmemBytes &&
        kNMax <= 2 * un::kNPass && un::kTmemSfbW + 2u * un::kTmemSfBank <= kTmemCols &&
        un::kPageCodes % 1024u == 0u,
    "big PROJ: two 256-row code stages and three A code slots fit the dynamic shared memory");
__device__ __forceinline__ bool active(int n) { return n > un::kWRows && n <= kNMax; }
} // namespace big
// The big pass's mbarriers (static shared memory; initialized by big_prefetch in NORM, invalidated
// at the end of phase_proj_big).
__shared__ __align__(8) uint64_t g_tp7m_big_bars[big::kBars];
// the dual pass's (N = 152 .. 192) last unit's two PROJ words, stored by kReleaseTid after its
// partial stores and read by producer thread 32 after kBarProjDone (proj_end), which makes that
// unit's releases
__shared__ uint32_t *g_tp7m_relw[2];

// NORM-time start of the big pass (phase_proj_prefetch, run by the producer warps at NORM start,
// not after the CTA's first NORM rows): producer thread 0 initializes the phase's 26 mbarriers
// (big::k*; fence.mbarrier_init; their other users pass the NORM -> PROJ CTA barrier first) and
// issues the first npf = min(kNormPages = 2, na, the CTA's pages) weight pages' codes into the
// fresh A slots (no empty wait: first use of each slot); the A issuer takes the rest of the first
// round at the PROJ start. The A slots lie above the NORM stash (2 S
// >= 77,824 > kNormSmemEnd = 72,192; static_assert below; the barriers are static shared memory),
// and nothing else uses those bytes before PROJ. Every producer thread records npf in proj_pf;
// phase_proj_big's A issuer starts at page item npf. Weights only (layer constants of this call's
// PROJ).
template <class Ctx_> __device__ void big_prefetch(const Ctx_ &c, int &proj_pf) {
  const int n = c.shape.n_tokens;
  const big::Layout L = big::layout(n);
  const CtaUnits cu = cta_units(c.cta, c.ir->active_heads, c.shape.n_tokens);
  const int units = cu.count();
  int total = 0;
  for (int i = 0; i < units; ++i)
    total += unit_at(c, cu, i, 0).npages;
  // at most kNormPages of the CTA's first pages during NORM, the rest of the first round at the
  // PROJ phase start (phase_proj_big: first-round slots, no wait)
  constexpr int kNormPages = 2;
  const int cap = int(L.na) < kNormPages ? int(L.na) : kNormPages;
  const int npf = total < cap ? total : cap;
  proj_pf = npf;
  if (c.tid != kConsumerThreads || units == 0)
    return;
  const uint32_t base = smem_u32(c.smem);
  auto bar = [&](int i) { return smem_u32(&g_tp7m_big_bars[i]); };
  for (int i = 0; i < 4; ++i) {
    mbar_init(bar(big::kAFull + i), 1u);
    mbar_init(bar(big::kAMma + i), 1u);
    mbar_init(bar(big::kSfa + i), 4u);
  }
  for (int i = 0; i < big::kNSub; ++i) { // the B sub-stages
    mbar_init(bar(big::kBFull + i), 1u);
    mbar_init(bar(big::kBEmpty + i), 1u);
  }
  for (int i = 0; i < 2; ++i)
    mbar_init(bar(big::kSfb + i), 4u);
  mbar_init(bar(big::kAccFull), 1u);
  mbar_init(bar(big::kAccFree), uint32_t(kConsumerWarps));
  mbar_init(bar(big::kAccFull1), 1u); // the second accumulator's pair (dual(N); unused otherwise)
  mbar_init(bar(big::kAccFree1), uint32_t(kConsumerWarps));
  mbar_fence_init();
  const uint64_t policy = l2_evict_first();
  uint32_t ia = 0;
#pragma unroll 1
  for (int i = 0; i < units && int(ia) < npf; ++i) {
    const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
    for (int j = 0; j < w.npages && int(ia) < npf; ++j, ++ia) {
      const uint32_t full = bar(big::kAFull + int(ia));
      mbar_arrive_expect_tx(full, un::kPageCodes); // the page's codes
      bulk_g2s_hint(base + L.a0 + ia * un::kPageCodes, w.pages + size_t(j) * un::kPageBytes,
                    un::kPageCodes, full, policy);
    }
  }
  // the row-scale rows (1,024 B) of every page of the CTA's units into L2 (weights of this call's
  // PROJ): the scale feed's __ldg of a page's row scales, issued one page ahead, then hits L2
  // instead of a cold HBM page
#pragma unroll 1
  for (int i = 0; i < units; ++i) {
    const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
    for (int j = 0; j < w.npages; ++j)
      prefetch_l2_bulk(w.pages + size_t(j) * un::kPageBytes + un::kPageSfOff,
                       un::kPageBytes - un::kPageSfOff);
  }
}
static_assert(2u * (256u * (un::kWRows + 8u)) >= norm::kNormSmemEnd,
              "big PROJ: the A slots lie above the NORM stash");

// The wide PROJ pass (N = 136 / 144) with dual accumulators on a CTA with two units (a main unit
// and its overflow tail unit, or a tail CTA's two tail units: proj_tail_per_cta(N <= 144) = 2;
// wide_consume_dual on the consumer warps, wide_mma_dual on producer warp 10, wide_epilogue_dual
// per unit). Unit i accumulates at TMEM column 0 (i even) or kAcc1W = 320 (i odd: [320, 464) is
// free in the wide pass beside the accumulator [0, 144), the SFA banks [256, 288) and the merged
// SFB banks [288, 320)). The MMAs of unit i + 1 run during unit i's epilogue: producer warp 10 (no
// role in the wide pass) issues every unit's MMAs back to back, unit i + 1's first one after the
// release of unit i - 1 (the other use of its accumulator), and the feed warps 0..3 feed unit i +
// 1's first kPreW pages before unit i's epilogue. The same MMAs (operands, K order, accumulate
// flags), commits, copies and epilogue stores as the engine's pass_mainloop_w / consume_pass_w path
// (the path of the CTAs with one unit): bitwise the same partials.
namespace wdual {
constexpr uint32_t kAcc1W = 320;
constexpr int kPreW = 2;
constexpr int kMaxUnits = 4;
static_assert(kAcc1W >= un::kTmemSfbW + 2u * un::kTmemSfBank &&
                  kAcc1W + uint32_t(un::kWRows) <= kTmemCols,
              "the wide pass's second accumulator past the scale banks");
static_assert(1 + pol::proj_tail_per_cta(un::kWRows) <= kMaxUnits &&
                  1 + pol::proj_tail_per_cta(136) <= kMaxUnits,
              "a wide-pass CTA's units fit the page tables of wide_mma_dual / wide_consume_dual");
} // namespace wdual
// Unit i's epilogue of the wide dual path (every consumer warp): acc_full of pass pass0 + i, the
// register epilogue of consume_pass_w from accumulator i & 1, its release (acc_free), the consumer
// barrier and the unit's two arrivals.
template <class Ctx_>
__device__ __forceinline__ void wide_epilogue_dual(const Ctx_ &c, const CtaUnits &cu, int i,
                                                   uint32_t pass0, UnitState &u) {
  const int n = c.shape.n_tokens, warp = c.warp, lane = c.lane;
  const uint32_t p = pass0 + uint32_t(i), accb = p & 1u;
  attn::tc_bar_wait(u.bars.acc_full(accb), (p >> 1) & 1u);
  attn::tc_fence_after();
  const Unit w = unit_at(c, cu, i, 0);
  const uint32_t acc_s =
      c.tmem + (uint32_t(warp & 3) * 32u << 16) + ((i & 1) != 0 ? wdual::kAcc1W : un::kTmemAcc);
  const int row = 32 * (warp & 3) + lane;
  const un::EpiStoreF32 epi{w.out, int(arena::kQkPartTok / 4)};
#pragma unroll 1
  for (int tok0 = 32 * (warp >> 2); tok0 < n; tok0 += 128) { // warp-uniform
    const int tok1 = tok0 + 64;
    float v0[32], v1[32];
    attn::tmem_ld_x32(acc_s + uint32_t(tok0), v0);
    if (tok1 < n)
      attn::tmem_ld_x32(acc_s + uint32_t(tok1), v1);
    attn::tc_ld_wait();
    epi(row, tok0, min(32, n - tok0), v0);
    if (tok1 < n)
      epi(row, tok1, min(32, n - tok1), v1);
  }
  un::pass_acc_release(u.bars, accb, lane);
  // every consumer thread's partial stores (tokens of both passes) precede the two releases; the
  // CTA's last unit's: after the PROJ -> ITEM CTA barrier (proj_end's) by kEntryThread
  // (proj_release_last_w)
  if (i + 1 == cu.count())
    return;
  consumer_sync();
  if (c.tid == kReleaseTid) {
    fence_release_gpu();
    red_relaxed_gpu_add(w.word, 1u);
    red_relaxed_gpu_add(unit_at(c, cu, i, 1).word, 1u);
  }
}
// The consumer side of the wide dual path: feed warps 0..3 feed the CTA's pages in order (the
// engine's global-memory feed of pass_mainloop_w: one page ahead, each bank after the MMA commit of
// its previous page), unit i + 1's first kPreW pages before unit i's epilogue; then every consumer
// warp runs unit i's epilogue (wide_epilogue_dual). The acc_full / acc_free pair of unit i is the
// engine's (pass0 + i) & 1, its phase (pass0 + i) >> 1, as in pass_mainloop_w. No wait of the feed
// depends on an epilogue (its waits are MMA commits of pages already issued, whose MMAs need only
// copies and earlier feeds), so the pre-feed cannot block the epilogue that follows it. The MMA
// issuer of the wide dual path: producer warp 10 (no role in the wide pass: warp 8 issues the A
// pages, warp 9 the B sub-stages), all 32 lanes converged, one elected lane per MMA and commit
// (mma_mx_w, tc_commit_elect): unit i's pages into accumulator i & 1, then its acc_full commit,
// then at once unit i + 1's pages (each after its feed, A copy and B sub-stage), its first MMA
// after the release of unit i - 1 (the accumulator's previous use). The same MMAs, commits and
// waits as pass_mainloop_w's MMA warp; the consumers run the feed and the epilogues
// (wide_consume_dual).
template <class Ctx_>
__device__ void wide_mma_dual(const Ctx_ &c, const CtaUnits &cu, int units, UnitState &u) {
  const int n = c.shape.n_tokens;
  const uint32_t tmem = __shfl_sync(0xffffffffu, c.tmem, 0),
                 bstage_s = smem_u32(c.smem) + un::kBStageOff;
  const un::BarAddrs &bars = u.bars;
  const uint32_t item0 = u.cons.item, bitem0 = u.cs.bitem, pass0 = u.cs.pass, prod0 = u.prod.item;
  uint32_t ph = u.cs.ph;
  const int nmw = un::mma_n(n);
  int pg_base[wdual::kMaxUnits] = {0, 0, 0, 0};
  int total = 0;
#pragma unroll 1
  for (int i = 0; i < units; ++i) {
    pg_base[i] = total;
    total += unit_at(c, cu, i, 0).npages;
  }
  const auto mma_page = [&](int ui, int j) {
    const uint32_t g = uint32_t(pg_base[ui] + j), item = item0 + g, slot = item & (kRingSlots - 1);
    const uint32_t bitem = bitem0 + g, stage = bitem & 1u, use = bitem >> 1;
    const uint32_t acc0 = tmem + ((ui & 1) != 0 ? wdual::kAcc1W : un::kTmemAcc);
    // this warp's arrival on the page's ring full barrier (count kProducerWarps: one per producer
    // warp; the producer loop's page_nowait makes it for warps 9 / 11, warp 8's lane the
    // expect_tx): the slot's previous page (item - 4) was issued by this warp after its own full
    // wait, so that phase completed and this arrival counts toward the page's phase; the phase
    // still needs warp 8's expect_tx and the copy's bytes (the NORM-time prefetch,
    // phase_proj_prefetch's produce_a, already made this warp's arrivals of the ring items below
    // its producer count prod0)
    if (c.lane == 0 && item >= prod0)
      mbar_arrive(u.cons.ring.full_s + slot * 8u);
    mbar_wait(u.cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
    mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
    mbar_wait(bars.sfb(stage), use & 1u);
    const uint32_t page_s = u.cons.ring.ring_s + slot * kRingSlotBytes,
                   stage_s = un::BGeoW::codes(bstage_s, stage);
    const uint32_t sfa = tmem + un::kTmemSfa + slot * un::kTmemSfBank,
                   sfbm = tmem + un::sfbm_col(stage);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint32_t sub = 2u * stage + uint32_t(q);
      mbar_wait(smem_u32(&un::g_wide_bsub_full[sub]), use & 1u);
      attn::tc_fence_after();
#pragma unroll
      for (int k = 4 * q; k < 4 * q + 4; ++k)
        un::mma_mx_w(acc0, un::desc_sw128(page_s + un::kstep_off(k)),
                     un::desc_sw128(stage_s + un::kstep_off_w(k)), un::idesc_kn(k, nmw),
                     sfa + 4u * uint32_t(k >> 2), sfbm + 8u * uint32_t(k >> 2),
                     uint32_t(j != 0 || k > 0));
      attn::tc_commit_elect(smem_u32(&un::g_wide_bsub_free[sub]));
    }
    attn::tc_commit_elect(bars.mma(slot));
    ph ^= 1u << slot;
  };
  // the release of the accumulator's previous use before a unit's first MMA: pass p waits
  // acc_free of pass p - 2
  const auto acc_wait = [&](int ui) {
    const uint32_t p = pass0 + uint32_t(ui);
    if (ui >= 2)
      mbar_wait(bars.acc_free(p & 1u), ((p - 2u) >> 1) & 1u);
    else if (ui == 0 && p > 0u) // the engine's previous pass (another phase's use of accumulator 0)
      mbar_wait(bars.acc_free((p - 1u) & 1u), ((p - 1u) >> 1) & 1u);
    attn::tc_fence_after();
  };
#pragma unroll 1
  for (int i = 0; i < units; ++i) {
    const int np = unit_at(c, cu, i, 0).npages;
    acc_wait(i);
#pragma unroll 1
    for (int j = 0; j < np; ++j)
      mma_page(i, j);
    attn::tc_commit_elect(bars.acc_full((pass0 + uint32_t(i)) & 1u));
  }
  __syncwarp();
  u.prod.item = item0 + uint32_t(total); // the producer ring count as the producer loop leaves it
}
template <class Ctx_>
__device__ void wide_consume_dual(const Ctx_ &c, const CtaUnits &cu, int units, UnitState &u) {
  const int n = c.shape.n_tokens, warp = c.warp, lane = c.lane;
  const uint32_t tmem = c.tmem;
  const un::BarAddrs &bars = u.bars;
  const uint32_t item0 = u.cons.item, bitem0 = u.cs.bitem, pass0 = u.cs.pass, ph0 = u.cs.ph;
  const int n1g = n - un::kNPass;
  const uint8_t *sfimg = c.arena + arena::kXqTcSf;
  const size_t b_pitch = size_t(kNCap) * 8u;
  // the first page g of each unit in the CTA's page order (unit 0's pages, then unit 1's, ...)
  int pg_base[wdual::kMaxUnits] = {0, 0, 0, 0};
  int total = 0;
#pragma unroll 1
  for (int i = 0; i < units; ++i) {
    pg_base[i] = total;
    total += unit_at(c, cu, i, 0).npages;
  }
  uint32_t ph = ph0;
  if (warp < 4) {
    // the scale feed (lane quarter = warp), one page ahead in the global page order
    const uint32_t quarter = uint32_t(warp * 32) << 16;
    {
      // each feed lane's acquire of the X-ready word (the B gate's word and target), before the
      // token scale loads
      const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
      const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
      while (!counter_reached(ld_acquire_gpu(ready.word), target))
        __nanosleep(32);
    }
    uint2 pa[4], pb[4], pc;
    const auto feed_load = [&](int ui, int j) {
      const Unit wu = unit_at(c, cu, ui, 0);
      const uint8_t *a_sf = wu.pages + un::kPageSfOff;
      const uint8_t *b_sf = sfimg + size_t(wu.page0) * b_pitch;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        pa[q] = __ldg(reinterpret_cast<const uint2 *>(a_sf + size_t(j) * un::kPageBytes +
                                                      size_t(32 * q + lane) * 8u));
        pb[q] = __ldcg(reinterpret_cast<const uint2 *>(b_sf + size_t(j) * b_pitch +
                                                       size_t(32 * q + lane) * 8u));
      }
      pc = lane < n1g ? __ldcg(reinterpret_cast<const uint2 *>(b_sf + size_t(j) * b_pitch +
                                                               size_t(un::kNPass + lane) * 8u))
                      : make_uint2(0u, 0u);
    };
    const auto feed_page = [&](int ui, int j, int npu) {
      const uint32_t g = uint32_t(pg_base[ui] + j), item = item0 + g,
                     slot = item & (kRingSlots - 1);
      const uint32_t stage = (bitem0 + g) & 1u, par = (ph >> slot) & 1u;
      uint32_t va[8], vb[8], vc[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        va[q] = pa[q].x;
        va[4 + q] = pa[q].y;
        vb[q] = pb[q].x;
        vb[4 + q] = pb[q].y;
        vc[q] = 0u;
        vc[4 + q] = 0u;
      }
      vc[0] = pc.x;
      vc[4] = pc.y;
      if (j + 1 < npu)
        feed_load(ui, j + 1);
      else if (ui + 1 < units)
        feed_load(ui + 1, 0);
      attn::tc_bar_wait(bars.mma(slot), par ^ 1u); // the slot's previous page retired its bank
      if (item >= 2u) // the stage's previous page (item - 2) retired its SFB banks (its MMA commit)
        attn::tc_bar_wait(bars.mma((item - 2u) & (kRingSlots - 1)), ((item - 2u) >> 2) & 1u);
      attn::tc_fence_after();
      attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + slot * un::kTmemSfBank, va);
      {
        const uint32_t wb[16] = {vb[0], vb[1], vb[2], vb[3], vc[0], 0u, 0u, 0u,
                                 vb[4], vb[5], vb[6], vb[7], vc[4], 0u, 0u, 0u};
        attn::tmem_st_x16u(tmem + quarter + un::sfbm_col(stage), wb);
      }
      attn::tc_st_wait();
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bars.sfa(slot));
        mbar_arrive(bars.sfb(stage));
      }
      ph ^= 1u << slot;
    };
    feed_load(0, 0);
    int pre = 0;
#pragma unroll 1
    for (int i = 0; i < units; ++i) {
      const int np = unit_at(c, cu, i, 0).npages;
#pragma unroll 1
      for (int j = pre; j < np; ++j)
        feed_page(i, j, np);
      pre = 0;
      if (i + 1 < units) {
        const int np1 = unit_at(c, cu, i + 1, 0).npages;
        pre = np1 < wdual::kPreW ? np1 : wdual::kPreW;
#pragma unroll 1
        for (int j = 0; j < pre; ++j)
          feed_page(i + 1, j, np1);
      }
      wide_epilogue_dual(c, cu, i, pass0, u);
    }
  } else {
    // warps 4..7: the epilogues only (the MMAs are issued by producer warp 10, wide_mma_dual)
#pragma unroll 1
    for (int i = 0; i < units; ++i)
      wide_epilogue_dual(c, cu, i, pass0, u);
  }
  // the engine's state at the end of the CTA's units (every warp the same values, as
  // pass_mainloop_w leaves them)
  uint32_t phe = ph0;
#pragma unroll 1
  for (int g = 0; g < total; ++g)
    phe ^= 1u << ((item0 + uint32_t(g)) & (kRingSlots - 1));
  u.cons.item = item0 + uint32_t(total);
  u.cs.bitem = bitem0 + uint32_t(total);
  u.cs.pass = pass0 + uint32_t(units);
  u.cs.ph = phe;
}

// The single-accumulator big pass (mma_n(N) > 192: two accumulators do not fit beside the scale
// banks; phase_proj_big_dual below serves N = 152 .. 192): the next unit's first kPreFeed pages fed
// before each unit's epilogue and the accumulator released right after the epilogue's last TMEM
// loads, no L2 prefetch of the later units' pages at the phase start, and its end (the barriers'
// invalidation after kEntryThread's last-commit waits, the producers' hand-off) in proj_end.
template <class Ctx_>
__device__ void phase_proj_big(const Ctx_ &c, const CtaUnits &cu, int units, UnitState &u) {
  const int proj_pf = u.proj_pf;
  const int n = c.shape.n_tokens;
  const big::Layout L = big::layout(n);
  const uint32_t base = smem_u32(c.smem);
  auto bar = [&](int i) { return smem_u32(&g_tp7m_big_bars[i]); };
  // the barriers were initialized in NORM (big_prefetch); the NORM -> PROJ CTA barrier separates
  // their init from every use below
  if (c.warp >= kConsumerWarps) {
    const int ptid = c.tid - kConsumerThreads;
    if (ptid == 0) {
      // no L2 prefetch of the later units' pages at the phase start
      // the A pages of every unit in order (weights: no gate)
      const uint64_t policy = l2_evict_first();
      uint32_t ia = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j, ++ia) {
          if (int(ia) < proj_pf) // issued during NORM (big_prefetch)
            continue;
          const uint32_t s = ia % L.na, k = ia / L.na;
          if (k > 0u) // the slot's previous page: its MMAs completed (the page commit)
            mbar_wait(bar(big::kAMma + int(s)), (k - 1u) & 1u);
          const uint32_t full = bar(big::kAFull + int(s));
          mbar_arrive_expect_tx(full, un::kPageCodes); // the page's codes
          bulk_g2s_hint(base + L.a0 + s * un::kPageCodes, w.pages + size_t(j) * un::kPageBytes,
                        un::kPageCodes, full, policy);
        }
      }
    } else if (ptid == 32) {
      // the B stages of every page after the X-ready gate (the image was stored by other CTAs'
      // generic stores)
      const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
      const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
      while (!counter_reached(ld_relaxed_gpu(ready.word), target))
        __nanosleep(32);
      un::operand_fence();
      const uint8_t *codes = c.arena + arena::kXqTc;
      uint32_t ib = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j, ++ib) {
          const uint32_t s = ib & 1u, k = ib >> 1;
          const int page = w.page0 + j;
          // K block q of the page into sub-stage 2 s + q once the sub-stage's previous K block
          // (page ib - 2) retired
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int sub = 2 * int(s) + q;
            if (k > 0u)
              mbar_wait(bar(big::kBEmpty + sub), (k - 1u) & 1u);
            const uint32_t full = bar(big::kBFull + sub);
            mbar_arrive_expect_tx(full, uint32_t(n) * 128u); // codes only; scales: the feed
            bulk_g2s(base + uint32_t(sub) * L.kpitch,
                     codes + size_t(2 * page + q) * size_t(kNCap) * 128, uint32_t(n) * 128u, full);
          }
        }
      }
    } else if (c.warp == kConsumerWarps + 2) {
      // the MMA warp: producer warp 10 (no other role in this phase), all 32 lanes converged: each
      // MMA / commit issued once by an elected lane
      const uint32_t tmem = c.tmem;
      uint32_t ca = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const int np = unit_at(c, cu, i, 0).npages;
        if (i > 0)
          mbar_wait(bar(big::kAccFree), uint32_t(i - 1) & 1u);
        attn::tc_fence_after();
        const uint32_t acc0 = tmem + un::kTmemAcc;
        const int nmb = un::mma_n(n);
#pragma unroll 1
        for (int j = 0; j < np; ++j) {
          const uint32_t item = ca + uint32_t(j), s = item % L.na, k = item / L.na, st = item & 1u,
                         kb = item >> 1;
          mbar_wait(bar(big::kAFull + int(s)), k & 1u);
          mbar_wait(bar(big::kSfa + int(s)), k & 1u);
          mbar_wait(bar(big::kSfb + int(st)), kb & 1u);
          const uint32_t page_s = base + L.a0 + s * un::kPageCodes, stage_s = base + st * L.stage;
          const uint32_t sfa = tmem + un::kTmemSfa + s * un::kTmemSfBank;
          const uint32_t sfbm = tmem + un::sfbm_col(st);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int sub = 2 * int(st) + q;
            mbar_wait(bar(big::kBFull + sub), kb & 1u);
            attn::tc_fence_after();
#pragma unroll
            for (int kk = 4 * q; kk < 4 * q + 4; ++kk) {
              const uint32_t boff = uint32_t(kk >> 2) * L.kpitch + uint32_t(kk & 3) * 32u;
              un::mma_mx_w(acc0, un::desc_sw128(page_s + un::kstep_off(kk)),
                           un::desc_sw128(stage_s + boff), un::idesc_kn(kk, nmb),
                           sfa + 4u * uint32_t(kk >> 2), sfbm + 8u * uint32_t(kk >> 2),
                           uint32_t(j > 0 || kk > 0));
            }
            attn::tc_commit_elect(bar(big::kBEmpty + sub));
          }
          attn::tc_commit_elect(bar(big::kAMma + int(s)));
        }
        attn::tc_commit_elect(bar(big::kAccFull));
        ca += uint32_t(np);
      }
      // every MMA of the pass issued: warp 11 ends its early-plan polls (item_plan_early_big; a
      // hint only, read by warp 11 alone, no data depends on it)
      if (c.lane == 0)
        *reinterpret_cast<volatile int *>(&g_tp7m_proj_issued) = 1;
    } else if (c.warp == kConsumerWarps + 3) {
      // producer warp 11 (no role in this pass): the early plans of the CTA's items (registers /
      // g_tp7m_plan1, ia_tp7m_item_phase.cuh item_plan_early_big), off the item phase's start
      item_plan_early_big(c, u);
    }
    __syncwarp();
  } else {
    const int warp = c.warp, lane = c.lane;
    const int n1 = n - un::kNPass;
    const uint32_t tmem = c.tmem;
    uint32_t ca = 0; // pages consumed (A items = B items)
    // the scale feed's loads: the token scales are read from the image (other CTAs' generic stores
    // of this call), so every feed lane acquires the X-ready word once (the B stages' gate, ptid
    // 32's) before any of them; the loads of a page's scales are issued one page ahead of its bank
    // stores (also across a unit's epilogue, into the next unit's first page), so their round trip
    // overlaps the bank waits / the epilogue instead of following them
    const uint8_t *sfimg = c.arena + arena::kXqTcSf;
    uint2 pxa[4], pxb[4],
        pxc[4]; // the next page's row / token scales of the lane (feed warps 0..3)
    // the row scales (weights) and the token scales (this call's image) of a page as two issue
    // steps, so the first page's row scales go out before the X-ready gate
    const auto sf_issue_a = [&](int ui, int pj) {
      const Unit wu = unit_at(c, cu, ui, 0);
      const uint8_t *ga =
          wu.pages + size_t(pj) * un::kPageBytes + un::kPageSfOff; // the page's row scales
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pxa[q] = __ldg(reinterpret_cast<const uint2 *>(ga + size_t(32 * q + lane) * 8u));
    };
    const auto sf_issue_b = [&](int ui, int pj) {
      const Unit wu = unit_at(c, cu, ui, 0);
      const uint8_t *gb =
          sfimg + size_t(wu.page0 + pj) * size_t(kNCap) * 8; // the page's token scales
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        pxb[q] = __ldcg(reinterpret_cast<const uint2 *>(gb + size_t(32 * q + lane) * 8u));
        pxc[q] = 32 * q + lane < n1 ? __ldcg(reinterpret_cast<const uint2 *>(
                                          gb + size_t(un::kNPass + 32 * q + lane) * 8u))
                                    : make_uint2(0u, 0u);
      }
    };
    const auto sf_issue = [&](int ui, int pj) {
      sf_issue_a(ui, pj);
      sf_issue_b(ui, pj);
    };
    if (warp < 4) {
      sf_issue_a(0, 0); // the first page's row scales (weights) before the gate
      const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
      const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
      while (!counter_reached(ld_acquire_gpu(ready.word), target))
        __nanosleep(32);
      sf_issue_b(0, 0); // the first page of the first unit (units > 0: phase_proj returns before
                        // this phase otherwise)
    }
    int pre = 0; // pages of unit i fed before unit i - 1's epilogue
#pragma unroll 1
    for (int i = 0; i < units; ++i) {
      const Unit w = unit_at(c, cu, i, 0);
      const int np = w.npages;
      // the next unit's first min(kPreFeed, pages) pages are fed before this unit's epilogue (as
      // the dual pass; the same bank waits: each bank's previous page retired it), so the MMA warp
      // issues them as soon as this unit's accumulator is released, which the epilogue below does
      // right after its last TMEM loads, during its stores
      const int np1 = i + 1 < units ? unit_at(c, cu, i + 1, 0).npages : 0;
      const int pf = np1 < big::kPreFeed ? np1 : big::kPreFeed;
      if (warp < 4) {
        // scale factors: lane quarter = warp
        const uint32_t quarter = uint32_t(warp * 32) << 16;
#pragma unroll 1
        for (int jj = pre; jj < np + pf; ++jj) {
          // page jj of this unit, or page jj - np of the next one (the pre-feed)
          const bool cur = jj < np;
          const int ui = cur ? i : i + 1, j = cur ? jj : jj - np, npu = cur ? np : np1;
          const uint32_t item = ca + uint32_t(jj), s = item % L.na, k = item / L.na, st = item & 1u,
                         kb = item >> 1;
          // this page's scales were loaded one page ahead (sf_issue); the next page's loads go out
          // here
          uint32_t va[8], vb[8], vc[8];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            va[q] = pxa[q].x;
            va[4 + q] = pxa[q].y;
            vb[q] = pxb[q].x;
            vb[4 + q] = pxb[q].y;
            vc[q] = pxc[q].x;
            vc[4 + q] = pxc[q].y;
          }
          if (j + 1 < npu)
            sf_issue(ui, j + 1);
          else if (ui + 1 < units)
            sf_issue(ui + 1, 0);
          // the scales come from global memory: no wait for the codes landing; then the bank
          // waits
          attn::tc_bar_wait(bar(big::kAMma + int(s)),
                            (k & 1u) ^ 1u); // the slot's previous page retired its SFA bank
          attn::tc_bar_wait(bar(big::kBEmpty + 2 * int(st)),
                            (kb & 1u) ^ 1u); // the stage's previous page: K block 0
          attn::tc_bar_wait(bar(big::kBEmpty + 2 * int(st) + 1),
                            (kb & 1u) ^ 1u); // and K block 1 retired its SFB columns
          attn::tc_fence_after();
          attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + s * un::kTmemSfBank, va);
          { // the merged SFB bank of the stage: tokens 0..127 at columns 0..3 / 8..11, 128..255
            // at 4..7 / 12..15
            const uint32_t wb[16] = {vb[0], vb[1], vb[2], vb[3], vc[0], vc[1], vc[2], vc[3],
                                     vb[4], vb[5], vb[6], vb[7], vc[4], vc[5], vc[6], vc[7]};
            attn::tmem_st_x16u(tmem + quarter + un::sfbm_col(st), wb);
          }
          attn::tc_st_wait();
          attn::tc_fence_before();
          __syncwarp();
          if (lane == 0) {
            mbar_arrive(bar(big::kSfa + int(s)));
            mbar_arrive(bar(big::kSfb + int(st)));
          }
        }
      }
      pre = pf;
      // no retire lane: the MMA warp's commits release the A slots (amma) and the B sub-stages
      // (bempty) directly
      ca += uint32_t(np);
      attn::tc_bar_wait(bar(big::kAccFull), uint32_t(i) & 1u);
      attn::tc_fence_after();
      // epilogue: warp w's rows 32 (w & 3) + lane, the 32-token chunks 32 (w >> 2) + 64 m < N
      // (column = token)
      const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + un::kTmemAcc;
      const int row = 32 * (warp & 3) + lane;
      const un::EpiStoreF32 epi{w.out, int(arena::kQkPartTok / 4)}; // FP32 partials
      // the warp's chunks two at a time (one tcgen05.wait::ld per pair), then their stores: the
      // same values. The accumulator's release (acc_free) right after the warp's last TMEM loads of
      // the unit (every TMEM load waited, tcgen05.fence::before_thread_sync), before that pair's
      // global stores, so the next unit's MMAs (first pages pre-fed above) run during them; one
      // pair at a time in registers
      static_assert(big::kNMax <= 2 * 128,
                    "an epilogue thread holds at most two 128-token pairs of chunks");
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int tok0 = 32 * (warp >> 2) + 128 * it, tok1 = tok0 + 64;
        if (tok0 < n) { // warp-uniform
          float v0[32], v1[32];
          attn::tmem_ld_x32(acc_s + uint32_t(tok0), v0);
          if (tok1 < n)
            attn::tmem_ld_x32(acc_s + uint32_t(tok1), v1);
          attn::tc_ld_wait();
          if (it == 1 ||
              tok0 + 128 >= n) { // the warp's last TMEM loads of the unit: release the accumulator
            attn::tc_fence_before();
            __syncwarp();
            if (lane == 0)
              mbar_arrive(bar(big::kAccFree));
          }
          epi(row, tok0, min(32, n - tok0), v0);
          if (tok1 < n)
            epi(row, tok1, min(32, n - tok1), v1);
        }
      }
      // every consumer thread's partial stores (tokens of both passes) precede the two releases
      // (every unit's, the last one's too: this pass does not defer them behind kBarProjDone as the
      // dual pass does); the releases by lane 0 of consumer warp 7 (no role in the unit main loop:
      // warps 0..3 feed the scales, producer warp 10 issues), so their fence does not delay the
      // next unit's scale feed
      consumer_sync();
      if (c.tid == kReleaseTid) {
        // one release fence for both arrivals (each relaxed add after it is a release pattern, as
        // rep_arrive): no second fence behind the first add's completion
        fence_release_gpu();
        red_relaxed_gpu_add(w.word, 1u);
        red_relaxed_gpu_add(unit_at(c, cu, i, 1).word, 1u);
      }
    }
  }
  // every commit of the phase completed before the barriers are invalidated: kEntryThread (warp 11
  // lane 0, after its early-plan role) waits the last phase of each A slot's amma and each
  // sub-stage's bempty (no later phase exists, so the parity wait cannot be overtaken), before its
  // kBarProjDone wait; every copy was waited by the MMA warp (afull / bfull) and every MMA by the
  // consumers' acc_full waits
  if (c.tid == kEntryThread) {
    uint32_t total = 0; // pages of the phase (A items = B items)
    for (int i = 0; i < units; ++i)
      total += uint32_t(unit_at(c, cu, i, 0).npages);
    for (uint32_t s = 0; s < L.na; ++s)
      if (total > s)
        attn::tc_bar_wait(bar(big::kAMma + int(s)), ((total - 1u - s) / L.na) & 1u);
    for (uint32_t x = 0; x < uint32_t(big::kNSub); ++x)
      if (2u * total > x)
        attn::tc_bar_wait(bar(big::kBEmpty + int(x)),
                          ((2u * total - 1u - x) / uint32_t(big::kNSub)) & 1u);
  }
  // the phase's barriers are invalidated by producer threads after kBarProjDone (proj_end)
}

// The big pass with dual accumulators (big::dual(N): N = 152 .. 192; phase_proj dispatches): the
// single-accumulator pass above with (1) unit i's accumulator i & 1 and its own acc_full / acc_free
// pair, the MMA warp's first MMA of unit i after the release of unit i - 2 (its accumulator's
// previous use), not of unit i - 1, and (2) the feed warps' feed of unit i + 1's first kPreFeed
// pages before unit i's epilogue (feed_page: the same bank waits; both passes pre-feed). This pass
// releases an accumulator after the epilogue's stores (the released accumulator is unit i + 2's),
// the single-accumulator pass after the epilogue's last TMEM loads. The same MMAs, copies, feeds
// and epilogue stores: bitwise the same partials.
template <class Ctx_>
__device__ void phase_proj_big_dual(const Ctx_ &c, const CtaUnits &cu, int units, UnitState &u) {
  const int proj_pf = u.proj_pf;
  const int n = c.shape.n_tokens;
  const big::Layout L = big::layout(n);
  const uint32_t base = smem_u32(c.smem);
  auto bar = [&](int i) { return smem_u32(&g_tp7m_big_bars[i]); };
  // the barriers were initialized in NORM (big_prefetch); the NORM -> PROJ CTA barrier separates
  // their init from every use below
  if (c.warp >= kConsumerWarps) {
    const int ptid = c.tid - kConsumerThreads;
    if (ptid == 0) {
      // no L2 prefetch of the later units' pages at the phase start
      // the A pages of every unit in order (weights: no gate)
      const uint64_t policy = l2_evict_first();
      uint32_t ia = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j, ++ia) {
          if (int(ia) < proj_pf) // issued during NORM (big_prefetch)
            continue;
          const uint32_t s = ia % L.na, k = ia / L.na;
          if (k > 0u) // the slot's previous page: its MMAs completed (the page commit)
            mbar_wait(bar(big::kAMma + int(s)), (k - 1u) & 1u);
          const uint32_t full = bar(big::kAFull + int(s));
          mbar_arrive_expect_tx(full, un::kPageCodes); // the page's codes
          bulk_g2s_hint(base + L.a0 + s * un::kPageCodes, w.pages + size_t(j) * un::kPageBytes,
                        un::kPageCodes, full, policy);
        }
      }
    } else if (ptid == 32) {
      // the B stages of every page after the X-ready gate (the image was stored by other CTAs'
      // generic stores)
      const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
      const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
      while (!counter_reached(ld_relaxed_gpu(ready.word), target))
        __nanosleep(32);
      un::operand_fence();
      const uint8_t *codes = c.arena + arena::kXqTc;
      uint32_t ib = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const Unit w = unit_at(c, cu, i, 0);
#pragma unroll 1
        for (int j = 0; j < w.npages; ++j, ++ib) {
          const uint32_t s = ib & 1u, k = ib >> 1;
          const int page = w.page0 + j;
          // K block q of the page into sub-stage 2 s + q once the sub-stage's previous K block
          // (page ib - 2) retired
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int sub = 2 * int(s) + q;
            if (k > 0u)
              mbar_wait(bar(big::kBEmpty + sub), (k - 1u) & 1u);
            const uint32_t full = bar(big::kBFull + sub);
            mbar_arrive_expect_tx(full, uint32_t(n) * 128u); // codes only; scales: the feed
            bulk_g2s(base + uint32_t(sub) * L.kpitch,
                     codes + size_t(2 * page + q) * size_t(kNCap) * 128, uint32_t(n) * 128u, full);
          }
        }
      }
    } else if (c.warp == kConsumerWarps + 2) {
      // the MMA warp: producer warp 10 (no other role in this phase), all 32 lanes converged: each
      // MMA / commit issued once by an elected lane
      const uint32_t tmem = c.tmem;
      const bool dl = big::dual(n);
      uint32_t ca = 0;
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const int np = unit_at(c, cu, i, 0).npages;
        // accumulator a of unit i (dual: i & 1, else 0), its use count u: wait for the release of
        // its previous use
        const uint32_t a = dl ? uint32_t(i) & 1u : 0u, u = dl ? uint32_t(i) >> 1 : uint32_t(i);
        if (u > 0u)
          mbar_wait(bar(a != 0u ? big::kAccFree1 : big::kAccFree), (u - 1u) & 1u);
        attn::tc_fence_after();
        const uint32_t acc0 = tmem + (a != 0u ? big::kAcc1 : un::kTmemAcc);
        const int nmb = un::mma_n(n);
#pragma unroll 1
        for (int j = 0; j < np; ++j) {
          const uint32_t item = ca + uint32_t(j), s = item % L.na, k = item / L.na, st = item & 1u,
                         kb = item >> 1;
          mbar_wait(bar(big::kAFull + int(s)), k & 1u);
          mbar_wait(bar(big::kSfa + int(s)), k & 1u);
          mbar_wait(bar(big::kSfb + int(st)), kb & 1u);
          const uint32_t page_s = base + L.a0 + s * un::kPageCodes, stage_s = base + st * L.stage;
          const uint32_t sfa = tmem + un::kTmemSfa + s * un::kTmemSfBank;
          const uint32_t sfbm = tmem + un::sfbm_col(st);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int sub = 2 * int(st) + q;
            mbar_wait(bar(big::kBFull + sub), kb & 1u);
            attn::tc_fence_after();
#pragma unroll
            for (int kk = 4 * q; kk < 4 * q + 4; ++kk) {
              const uint32_t boff = uint32_t(kk >> 2) * L.kpitch + uint32_t(kk & 3) * 32u;
              un::mma_mx_w(acc0, un::desc_sw128(page_s + un::kstep_off(kk)),
                           un::desc_sw128(stage_s + boff), un::idesc_kn(kk, nmb),
                           sfa + 4u * uint32_t(kk >> 2), sfbm + 8u * uint32_t(kk >> 2),
                           uint32_t(j > 0 || kk > 0));
            }
            attn::tc_commit_elect(bar(big::kBEmpty + sub));
          }
          attn::tc_commit_elect(bar(big::kAMma + int(s)));
        }
        attn::tc_commit_elect(bar(a != 0u ? big::kAccFull1 : big::kAccFull));
        ca += uint32_t(np);
      }
      // every MMA of the pass issued: warp 11 ends its early-plan polls (item_plan_early_big; a
      // hint only, read by warp 11 alone, no data depends on it)
      if (c.lane == 0)
        *reinterpret_cast<volatile int *>(&g_tp7m_proj_issued) = 1;
    } else if (c.warp == kConsumerWarps + 3) {
      // producer warp 11 (no role in this pass): the early plans of the CTA's items (registers /
      // g_tp7m_plan1, ia_tp7m_item_phase.cuh item_plan_early_big), off the item phase's start
      item_plan_early_big(c, u);
    }
    __syncwarp();
  } else {
    const int warp = c.warp, lane = c.lane;
    const int n1 = n - un::kNPass;
    const uint32_t tmem = c.tmem;
    uint32_t ca = 0; // pages consumed (A items = B items)
    // the scale feed's loads: the token scales are read from the image (other CTAs' generic stores
    // of this call), so every feed lane acquires the X-ready word once (the B stages' gate, ptid
    // 32's) before any of them; the loads of a page's scales are issued one page ahead of its bank
    // stores (also across a unit's epilogue, into the next unit's first page), so their round trip
    // overlaps the bank waits / the epilogue instead of following them
    const uint8_t *sfimg = c.arena + arena::kXqTcSf;
    uint2 pxa[4], pxb[4],
        pxc[4]; // the next page's row / token scales of the lane (feed warps 0..3)
    // the row scales (weights) and the token scales (this call's image) of a page as two issue
    // steps, so the first page's row scales go out before the X-ready gate
    const auto sf_issue_a = [&](int ui, int pj) {
      const Unit wu = unit_at(c, cu, ui, 0);
      const uint8_t *ga =
          wu.pages + size_t(pj) * un::kPageBytes + un::kPageSfOff; // the page's row scales
#pragma unroll
      for (int q = 0; q < 4; ++q)
        pxa[q] = __ldg(reinterpret_cast<const uint2 *>(ga + size_t(32 * q + lane) * 8u));
    };
    const auto sf_issue_b = [&](int ui, int pj) {
      const Unit wu = unit_at(c, cu, ui, 0);
      const uint8_t *gb =
          sfimg + size_t(wu.page0 + pj) * size_t(kNCap) * 8; // the page's token scales
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        pxb[q] = __ldcg(reinterpret_cast<const uint2 *>(gb + size_t(32 * q + lane) * 8u));
        pxc[q] = 32 * q + lane < n1 ? __ldcg(reinterpret_cast<const uint2 *>(
                                          gb + size_t(un::kNPass + 32 * q + lane) * 8u))
                                    : make_uint2(0u, 0u);
      }
    };
    const auto sf_issue = [&](int ui, int pj) {
      sf_issue_a(ui, pj);
      sf_issue_b(ui, pj);
    };
    if (warp < 4) {
      sf_issue_a(0, 0); // the first page's row scales (weights) before the gate
      const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
      const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
      while (!counter_reached(ld_acquire_gpu(ready.word), target))
        __nanosleep(32);
      sf_issue_b(0, 0); // the first page of the first unit (units > 0: phase_proj returns before
                        // this phase otherwise)
    }
    // the scale feed of page j of unit ui (CTA page item `item`), the body of the feed loop: this
    // page's scales were loaded one page ahead (sf_issue); the next page's loads go out here; then
    // the bank waits and stores
    const auto feed_page = [&](int ui, int j, int npu, uint32_t item) {
      const uint32_t quarter = uint32_t(warp * 32) << 16;
      const uint32_t s = item % L.na, k = item / L.na, st = item & 1u, kb = item >> 1;
      uint32_t va[8], vb[8], vc[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        va[q] = pxa[q].x;
        va[4 + q] = pxa[q].y;
        vb[q] = pxb[q].x;
        vb[4 + q] = pxb[q].y;
        vc[q] = pxc[q].x;
        vc[4 + q] = pxc[q].y;
      }
      if (j + 1 < npu)
        sf_issue(ui, j + 1);
      else if (ui + 1 < units)
        sf_issue(ui + 1, 0);
      // the scales come from global memory: no wait for the codes landing; then the bank waits
      attn::tc_bar_wait(bar(big::kAMma + int(s)),
                        (k & 1u) ^ 1u); // the slot's previous page retired its SFA bank
      attn::tc_bar_wait(bar(big::kBEmpty + 2 * int(st)),
                        (kb & 1u) ^ 1u); // the stage's previous page: K block 0
      attn::tc_bar_wait(bar(big::kBEmpty + 2 * int(st) + 1),
                        (kb & 1u) ^ 1u); // and K block 1 retired its SFB columns
      attn::tc_fence_after();
      attn::tmem_st_x8(tmem + quarter + un::kTmemSfa + s * un::kTmemSfBank, va);
      { // the merged SFB bank of the stage: tokens 0..127 at columns 0..3 / 8..11, 128..255 at 4..7
        // / 12..15
        const uint32_t wb[16] = {vb[0], vb[1], vb[2], vb[3], vc[0], vc[1], vc[2], vc[3],
                                 vb[4], vb[5], vb[6], vb[7], vc[4], vc[5], vc[6], vc[7]};
        attn::tmem_st_x16u(tmem + quarter + un::sfbm_col(st), wb);
      }
      attn::tc_st_wait();
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bar(big::kSfa + int(s)));
        mbar_arrive(bar(big::kSfb + int(st)));
      }
    };
    const bool dl = big::dual(n);
    int pre = 0; // pages of the current unit fed before the previous unit's epilogue
#pragma unroll 1
    for (int i = 0; i < units; ++i) {
      const Unit w = unit_at(c, cu, i, 0);
      const int np = w.npages;
      if (warp < 4) {
        // scale factors: lane quarter = warp
#pragma unroll 1
        for (int j = pre; j < np; ++j)
          feed_page(i, j, np, ca + uint32_t(j));
        // dual: the next unit's first kPreFeed pages here, before this unit's epilogue, so the MMA
        // warp issues them into the other accumulator meanwhile (the same waits: each bank's
        // previous page retired it)
        if (dl && i + 1 < units) {
          const int np1 = unit_at(c, cu, i + 1, 0).npages;
          const int pf = np1 < big::kPreFeed ? np1 : big::kPreFeed;
#pragma unroll 1
          for (int j = 0; j < pf; ++j)
            feed_page(i + 1, j, np1, ca + uint32_t(np) + uint32_t(j));
        }
      }
      pre = dl && i + 1 < units ? min(big::kPreFeed, unit_at(c, cu, i + 1, 0).npages) : 0;
      // no retire lane: the MMA warp's commits release the A slots (amma) and the B sub-stages
      // (bempty) directly
      ca += uint32_t(np);
      // accumulator a of unit i, its use u (dual: i & 1, i >> 1; else 0, i)
      const uint32_t a = dl ? uint32_t(i) & 1u : 0u, u = dl ? uint32_t(i) >> 1 : uint32_t(i);
      attn::tc_bar_wait(bar(a != 0u ? big::kAccFull1 : big::kAccFull), u & 1u);
      attn::tc_fence_after();
      // epilogue: warp w's rows 32 (w & 3) + lane, the 32-token chunks 32 (w >> 2) + 64 m < N
      // (column = token)
      const uint32_t acc_s =
          tmem + (uint32_t(warp & 3) * 32u << 16) + (a != 0u ? big::kAcc1 : un::kTmemAcc);
      const int row = 32 * (warp & 3) + lane;
      const un::EpiStoreF32 epi{w.out, int(arena::kQkPartTok / 4)}; // FP32 partials
      // the warp's chunks two at a time (one tcgen05.wait::ld per pair), then their stores: the
      // same values
#pragma unroll 1
      for (int tok0 = 32 * (warp >> 2); tok0 < n; tok0 += 128) {
        const int tok1 = tok0 + 64;
        float v0[32], v1[32];
        attn::tmem_ld_x32(acc_s + uint32_t(tok0), v0);
        if (tok1 < n)
          attn::tmem_ld_x32(acc_s + uint32_t(tok1), v1);
        attn::tc_ld_wait();
        epi(row, tok0, min(32, n - tok0), v0);
        if (tok1 < n)
          epi(row, tok1, min(32, n - tok1), v1);
      }
      attn::tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bar(a != 0u ? big::kAccFree1 : big::kAccFree));
      // every consumer thread's partial stores (tokens of both passes) precede the two releases;
      // the CTA's last unit's: kReleaseTid leaves its two words in g_tp7m_relw and producer thread
      // 32 releases after kBarProjDone (proj_end), so no consumer waits on a consumer barrier or a
      // release fence after its last stores; the releases by lane 0 of consumer warp 7 (no role in
      // the unit main loop: warps 0..3 feed the scales, producer warp 10 issues), so their fence
      // does not delay the next unit's scale feed
      if (i + 1 == units) {
        if (c.tid == kReleaseTid) {
          g_tp7m_relw[0] = w.word;
          g_tp7m_relw[1] = unit_at(c, cu, i, 1).word;
        }
        continue;
      }
      consumer_sync();
      if (c.tid == kReleaseTid) {
        // one release fence for both arrivals (each relaxed add after it is a release pattern, as
        // rep_arrive): no second fence behind the first add's completion
        fence_release_gpu();
        red_relaxed_gpu_add(w.word, 1u);
        red_relaxed_gpu_add(unit_at(c, cu, i, 1).word, 1u);
      }
    }
  }
  // every commit of the phase completed before the barriers are invalidated: kEntryThread (warp 11
  // lane 0, after its early-plan role) waits the last phase of each A slot's amma and each
  // sub-stage's bempty (no later phase exists, so the parity wait cannot be overtaken), before its
  // kBarProjDone wait; every copy was waited by the MMA warp (afull / bfull) and every MMA by the
  // consumers' acc_full waits
  if (c.tid == kEntryThread) {
    uint32_t total = 0; // pages of the phase (A items = B items)
    for (int i = 0; i < units; ++i)
      total += uint32_t(unit_at(c, cu, i, 0).npages);
    for (uint32_t s = 0; s < L.na; ++s)
      if (total > s)
        attn::tc_bar_wait(bar(big::kAMma + int(s)), ((total - 1u - s) / L.na) & 1u);
    for (uint32_t x = 0; x < uint32_t(big::kNSub); ++x)
      if (2u * total > x)
        attn::tc_bar_wait(bar(big::kBEmpty + int(x)),
                          ((2u * total - 1u - x) / uint32_t(big::kNSub)) & 1u);
  }
  // the phase's barriers are invalidated by producer threads after kBarProjDone (proj_end)
}

} // namespace proj

// The producer warps during NORM (ia_tp7m_norm.cuh): the first min(4, pages) A pages of the CTA's
// first PROJ unit into the ring (weights only, read by this call's PROJ; the NORM stash lies below
// the ring); phase_proj then skips that unit's produce_a. Every producer thread computes the same
// unit and count. Only the PROJ paths that stream their pages through the ring take this ring
// prefetch: the big wide path (proj::big) runs its own pipeline and never consumes ring items; its
// own A slots and barriers take its first pages instead (big_prefetch, which sets u.proj_pf). No
// pass L2-prefetches the pages of the CTA's later units at the PROJ phase start.
template <class Ctx_> __device__ void phase_proj_prefetch(const Ctx_ &c, UnitState &u) {
  if (proj::big::active(c.shape.n_tokens)) {
    proj::big_prefetch(c, u.proj_pf);
    return;
  }
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads, c.shape.n_tokens);
  if (cu.count() == 0)
    return;
  // the wide pass's B sub-stage barriers (ia_attn_unit.cuh g_wide_bsub_*), by producer thread 0,
  // fenced; the NORM -> PROJ CTA barrier orders the initialization before their first use in the
  // wide PROJ pass
  if (attn::unit::wide_call(c.shape.n_tokens) && u.prod.ptid == 0) {
    attn::unit::init_wide_bsub();
    mbar_fence_init();
  }
  const proj::Unit w = proj::unit_at(c, cu, 0, 0);
  const int pf = w.npages < kRingSlots ? w.npages : kRingSlots;
  attn::unit::produce_a(u.prod, w.pages, 0, pf);
  u.proj_pf = pf;
}

// The end of PROJ: the wide pass ends with phase_boundary (its last unit's release is
// proj_release_last_w's: kEntryThread, after that CTA barrier); for N = 152 .. 256 (the big
// passes; every CTA) no CTA barrier for the consumers: each consumer thread arrives on named
// barrier kBarProjDone (bar.arrive: release at CTA scope; its last PROJ stores, fenced TMEM
// accesses and mbarrier arrivals precede it) and goes to QKFIN (no shared memory, TMEM or barrier
// of PROJ); the 128 producer threads wait on it (bar.sync, 256 + 128 = kBlock threads, once per
// call), fence and drain as phase_boundary does; on the big passes (a CTA with units) producer
// threads 0 .. kBars - 1 invalidate the pass's mbarriers (kEntryThread waited every amma / bempty
// commit before its wait; every copy and MMA was waited, the consumers' last arrivals precede
// theirs); every unit's release is the big pass's (kReleaseTid after the consumer barrier) except
// the dual pass's last unit's (N = 152 .. 192: producer thread ptid 32 after this bar.sync,
// below). The producers then run the item setup. So another CTA's QKFIN of a dual call may wait
// for this CTA's producer threads to reach kBarProjDone; they wait only for this CTA's consumers
// and their own copies / MMAs.
constexpr int kBarProjDone = 13;
template <class Ctx_> __device__ __forceinline__ void proj_end(const Ctx_ &c) {
  if (!proj::big::active(c.shape.n_tokens)) { // the wide pass (N = 136 / 144): the CTA barrier
    phase_boundary();
    return;
  }
  __syncwarp();
  if (c.warp < kConsumerWarps) {
    attn::tc_fence_before();
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarProjDone), "n"(kBlock) : "memory");
    return;
  }
  asm volatile("bar.sync %0, %1;" ::"n"(kBarProjDone), "n"(kBlock) : "memory");
  attn::tc_fence_after();
  const int n = c.shape.n_tokens;
  if (proj::big::active(n)) {
    const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads, n);
    const int units = cu.count();
    const int ptid = c.tid - kConsumerThreads;
    if (units > 0) {
      static_assert(proj::big::kBars <= kProducerThreads,
                    "one invalidating producer thread per big-pass barrier");
      if (ptid < proj::big::kBars)
        mbar_inval(smem_u32(&proj::g_tp7m_big_bars[ptid]));
      // the dual pass's last unit's releases: every consumer's partial stores (and kReleaseTid's
      // word stores) precede its kBarProjDone arrival, which this thread's bar.sync observed; then
      // the release pattern
      if (ptid == 32 && proj::big::dual(n)) {
        fence_release_gpu();
        red_relaxed_gpu_add(proj::g_tp7m_relw[0], 1u);
        red_relaxed_gpu_add(proj::g_tp7m_relw[1], 1u);
      }
    }
  }
  phase_drain();
}
template <class Ctx_> __device__ void phase_proj_body(const Ctx_ &c, UnitState &u);
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u) {
  phase_proj_body(c, u);
  proj_end(c);
}
template <class Ctx_> __device__ void phase_proj_body(const Ctx_ &c, UnitState &u) {
  namespace un = attn::unit;
  const int n = c.shape.n_tokens;
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads, c.shape.n_tokens);
  const int units = cu.count();
  if (units == 0)
    return;
  const uint32_t bstage_s = smem_u32(c.smem) + un::kBStageOff;
  if (proj::big::active(n)) { // 144 < N <= 256: one big wide pass per unit, own pipeline
    // N = 152 .. 192: dual accumulators (proj::phase_proj_big_dual); above, the single-accumulator
    // pass
    if (proj::big::dual(n))
      proj::phase_proj_big_dual(c, cu, units, u);
    else
      proj::phase_proj_big(c, cu, units, u);
    return;
  }
  // every other call of the instance is a wide call (kNPass < N <= kWRows: N = 136 / 144)
  static_assert(tp7m_policy::kNMin > un::kNPass && tp7m_policy::kNMax <= proj::big::kNMax,
                "every call of the instance is a wide call or a big pass");
  // N = 136 / 144: every unit runs ONE wide pass over the call's tokens (each weight page enters
  // the ring once; ONE MMA per K32 step over all N tokens, M128 x N mma_n(N), accumulator column
  // = token, ia_attn_unit.cuh "wide passes"); after its single epilogue it makes the arrivals of
  // both 128-token passes (line kCntProjUnit + 0 and + 1, word head), so every line gets
  // proj_unit_arrivals per pass and call.
  if (c.warp >= kConsumerWarps) {
    const Counter ready = rep_counter(c.arena, c.shape.n_requests, c.cta);
    const uint32_t target = counter_target(x_ready_arrivals(n), c.use);
    auto gate = [&]() { // 32 ns back-off
      while (!counter_reached(ld_relaxed_gpu(ready.word), target))
        __nanosleep(32);
      un::operand_fence();
    };
    // no L2 prefetch of the later units' pages at the phase start (as the big passes: the ring's
    // A-copy thread issues only its copies)
    if (units >= 2 && c.warp == kConsumerWarps + 2) {
      // two or more units: producer warp 10 issues the MMAs (proj::wide_mma_dual, dual
      // accumulators), with its per-page ring arrival; it runs no copy role
      proj::wide_mma_dual(c, cu, units, u);
    } else
#pragma unroll 1
      for (int i = 0; i < units; ++i) {
        const proj::Unit w = proj::unit_at(c, cu, i, 0);
        const int pf = w.npages < kRingSlots ? w.npages : kRingSlots;
        if (i != 0 || u.proj_pf != pf) // the first unit's pages were issued during NORM
          for (int j = 0; j < pf;
               ++j) // on the MMA commit of the slot's previous page (ring_page_commit)
            un::ring_page_commit(u.prod, u.bars, w.pages + size_t(j) * un::kPageBytes,
                                 un::kPageBytes);
        const un::BImage img{
            c.arena + arena::kXqTc, c.arena + arena::kXqTcSf, kNCap, w.page0, 0, n};
        // A / B refills on the MMA commits of the pages that last read the slot / stage (the
        // pass's scale feed reads global memory)
        un::produce_pass_w(u.prod, u.bs, u.bars, bstage_s, w.pages, w.npages, pf, img, gate);
      }
    // producer warps 8 / 9 make the early plan of the CTA's item 0 / 1 (registers only, never
    // waits) while the consumer warps finish the last unit (ia_tp7m_item_phase.cuh
    // item_plan_early). Not on the big pass (N > 144): there producer warps 8 / 9 issue their
    // last copies close to the end of the MMAs, and the plan's two round trips would hold the
    // phase's closing barrier back; the big pass makes its early plans on warp 11 during the pass
    // (item_plan_early_big, phase_proj_big)
    __syncwarp();
    item_plan_early(c, u);
  } else if (units >= 2) {
    // two units: the dual-accumulator path (proj::wide_consume_dual; the MMAs on producer warp
    // 10), the next unit's MMAs during this unit's epilogue
    proj::wide_consume_dual(c, cu, units, u);
  } else {
#pragma unroll 1
    for (int i = 0; i < units; ++i) {
      const proj::Unit w = proj::unit_at(c, cu, i, 0);
      // the scale feed from global memory: the unit's page row scales, the xq image's token
      // scales after each feed lane's acquire of the X-ready word (the B gate's word and target)
      un::FeedSrc fs;
      fs.a_sf = w.pages + un::kPageSfOff;
      fs.b_sf = c.arena + arena::kXqTcSf + size_t(w.page0) * size_t(kNCap) * 8u;
      fs.b_pitch = size_t(kNCap) * 8u;
      fs.gw[0] = rep_counter(c.arena, c.shape.n_requests, c.cta).word;
      fs.gt[0] = counter_target(x_ready_arrivals(n), c.use);
      un::consume_pass_w(u.cons, u.cs, u.bars, bstage_s, c.tmem, w.npages, n,
                         un::EpiStoreF32{w.out, int(arena::kQkPartTok / 4)}, c.lane, c.warp, fs);
      // every consumer thread's partial stores (tokens of both passes) precede the two releases;
      // the CTA's last unit's: after the PROJ -> ITEM CTA barrier (proj_end's) by kEntryThread
      // (proj_release_last_w)
      if (i + 1 == units)
        continue;
      consumer_sync();
      if (c.tid == kReleaseTid) { // off the scale-feed warps
        fence_release_gpu();      // one release fence for both arrivals (relaxed adds after it:
                                  // release patterns)
        red_relaxed_gpu_add(w.word, 1u);
        red_relaxed_gpu_add(proj::unit_at(c, cu, i, 1).word, 1u);
      }
    }
  }
}

// The release of the CTA's last PROJ unit of the wide pass (N = 136 / 144), made by kEntryThread
// (warp 11 lane 0) right after the PROJ -> ITEM CTA barrier (proj_end's phase_boundary on the wide
// pass) (phase_qkfin_item: the producer branch's first statement, before the item setup), not by
// kReleaseTid before it: every consumer thread's partial stores of the unit precede that
// barrier, which precedes this thread's fence.release.gpu (cumulativity through bar.sync), then the
// relaxed adds on the unit's words of both pass lines (release patterns, as every other unit's
// release). The same words and arrivals per call (one per unit and pass line); the thread waits for
// nothing before it. So no thread of the CTA waits at that barrier for the release fence.
template <class Ctx_> __device__ __forceinline__ void proj_release_last_w(const Ctx_ &c) {
  const int n = c.shape.n_tokens;
  if (c.tid != kEntryThread || !attn::unit::wide_call(n))
    return;
  const proj::CtaUnits cu = proj::cta_units(c.cta, c.ir->active_heads, n);
  const int units = cu.count();
  if (units == 0)
    return;
  fence_release_gpu();
  red_relaxed_gpu_add(proj::unit_at(c, cu, units - 1, 0).word, 1u);
  red_relaxed_gpu_add(proj::unit_at(c, cu, units - 1, 1).word, 1u);
}

} // namespace tp7m
} // namespace m3ia
