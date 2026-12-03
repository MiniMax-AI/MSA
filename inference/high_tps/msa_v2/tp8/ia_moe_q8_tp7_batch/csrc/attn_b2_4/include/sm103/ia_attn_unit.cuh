#pragma once
// tcgen05 projection unit of the multi-request attention (PROJ and OPROJ share it): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, taken 128 at a time (a pass); the MMA shape is
// M128 x N x K32 (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with one UE8M0
// scale per row and K32 block), N = 128 on the two 128-token B stages, N = the pass width rounded
// up to 16 (16 tokens) or 8 (more tokens) on the compact stages (idesc_kn, mma_n); the bulk-copy
// sizes of the token operand and the epilogue range follow N, and column n of the result depends on
// token n alone.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// ia_unit_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch with the same geometry
//       ([kblk 2][token 128][128 B] + [token 128][8 B]) from the image's K-block-major columns
//       (codes [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok
//       rows each; two stages at op scratch [0, 67,584) (or eight compact stages of 32 tokens in
//       the same bytes, below).
// Tensor memory (columns of the CTA's 512-column allocation): two accumulators [0, 128) / [128,
// 256) (pass p in accumulator p & 1; lane = weight row, column = token; a dual pass of at most 32
// tokens keeps its two sub-accumulators at + 0 and + kSubAccStride = 32 of its accumulator), four
// SFA banks [256, 288) (8 columns per ring slot), two SFB banks [288, 304) (8 columns per B stage;
// the eight compact stages' at [432, 496)). A bank holds, for the page's two groups of four K32
// blocks, the four-column scale layout of the MMA (column c of a group = the scale words of rows 32
// c .. 32 c + 31, the same words in every lane quarter; the MMA's scale-factor ids select the byte
// = the K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its
// SFA from lane quarter q, column q, and the SFB of token group g from lane quarter q, column g, so
// every quarter holds all four SFB columns and its own SFA column; the full copy in every quarter
// is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, all four warps: the A pages through the ring in page order (Producer::page: lane 0
//     of producer warp item mod 4 waits the slot's empty phase and copies the page, its
//     arrive.expect_tx full[slot]'s only arrival, the other producer threads only count the item;
//     they do not meet their warp at the pass end: the gateless warps wait X-ready at the end of
//     PROJ, and every producer warp meets the others after its OPROJ units); lanes 2 and 3 of
//     producer warp i (ptid 32 i + 2, 32 i + 3) each pass the gate themselves (a lane also leaves
//     on the CTA's gate flag, set by a gate lane that saw the gate open: gate_wait) and fill
//     gate-time B stages i and i + 4 (8 compact stages, one stage per lane, off the copy-issuing
//     lane 0; 2 stages: lanes 2 of warps 0 and 1), then ptid 34 refills B_{j + kAhead} once page
//     j + prefetched entered the ring (produce_pass);
//   consumer warps 0..3: the scale factors of each page into the banks as the page and its B
//     stage land, at most the ring depth ahead of the MMAs (a bank is rewritten only after the
//     MMAs of its previous page retired), then their own arrivals on the slot's ring empty and the
//     stage's bempty;
//   the MMA lanes, the elected lane of consumer warp 4 and of consumer warp 6 (kMmaLanes = 2): the
//     MMAs (eight per page) and the commits (per page by the page's lane: the slot's ring empty,
//     the stage's bempty and mma[slot]; acc_full at the pass end by both lanes, count
//     kAccFullArrivals); every pass is a dual pass: page j from lane j mod 2 into sub-accumulator
//     j mod 2 (columns acc_col + kSubAccStride (j mod 2)) (no retire lane: the page's MMAs release
//     the ring slot and the B stage through their own commits);
//   the consumer warps: the epilogue of the pass (tcgen05.ld of the pass's column chunks into
//     registers, the pass's sub-accumulators summed with round-to-nearest in sub-accumulator
//     order (ld_pass_sum / ld_pass_sum16), the caller's callback per (row, chunk)), then every
//     consumer warp's acc_free arrival (lane 0, after its own acc_full wait). Which warps load: a
//     compact pass of at most 32 tokens on both warp halves, warp half h = w >> 2 its half-pass
//     chunk (half_tok0 / half_tok_n: 8 + 8, 16 + 8 or 16 + 16 tokens), in the OPROJ units and in
//     the CTA's last PROJ unit (consume_pass split_all); the PROJ units before a CTA's last (kSplit
//     without split_all) on warps 4..7 alone, whose warps 0..3 load nothing and go on to the next
//     unit's scale feed once acc_full completed (they still arrive on acc_free).
// A warp that executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads) never
// holds a single-thread loop at the same time: the issue lanes run their loops to the end before
// their warps rejoin for the epilogue.
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot: the ring also carries pages that are not unit pages), the accumulator
// barriers from the pass count.
// Epilogues: consume_pass (register callback: PROJ, OPROJ kh = 1) and consume_pass_staged_pre (an
// FP32 pre-rounding callback, optionally two TMEM chains, bf16 staging + record callback: OPROJ kh
// = 0).
#include "ia_m3_quant.cuh"
#include "ia_tc_common.cuh"
#include "ia_unit_layout.h"

namespace m3ia {
namespace attn {
namespace unit {

// Geometry under the engine's short names (ia_unit_layout.h), bound to the CTA's ring and op
// scratch.
constexpr int kTile = unit_geom::kTileRows;
constexpr int kNPass = unit_geom::kPassTokens;
constexpr int kPageK = unit_geom::kPageK;
constexpr int kMmaK = unit_geom::kSfK;
constexpr int kKSteps = unit_geom::kKSteps;
constexpr uint32_t kKblkBytes = unit_geom::kKBlockBytes;
constexpr uint32_t kPageCodes = unit_geom::kPageCodeBytes;
constexpr uint32_t kPageSfOff = kPageCodes;
constexpr uint32_t kPageBytes = unit_geom::kPageBytes;
static_assert(kTile == 128 && kNPass == 128 && kPageK == 256 && kMmaK == 32 && kKSteps == 8 &&
                  kKblkBytes == 16384 && kPageBytes == kRingSlotBytes &&
                  unit_geom::kRingSlotsUnit == uint32_t(kRingSlots) &&
                  unit_geom::sf_off(0, 0) == kPageSfOff &&
                  unit_geom::code_off(0, unit_geom::kKBlock) == kKblkBytes,
              "one unit page is one ring slot: two pre-swizzled K blocks, then the scale rows");
static_assert(
    kPageSfOff == kRingCodeBytes && kPageBytes - kPageSfOff == kRingSfBytes,
    "a page's two ring copies: the codes [0, kPageSfOff), the scale rows [kPageSfOff, kPageBytes)");
constexpr uint32_t kBStageBytes = kPageBytes;
constexpr int kBStages = int(unit_geom::kBStages);
constexpr uint32_t kBStageOff = unit_geom::kBStageOff;
constexpr uint32_t kBStageEnd = unit_geom::kBStageEnd;
static_assert(kBStages == 2 && kBStageEnd == kBStageOff + uint32_t(kBStages) * kBStageBytes &&
                  kBStageEnd <= kOpScratchBytes && kBStageOff % 1024 == 0 &&
                  unit_geom::kScratchEnd <= kOpScratchBytes,
              "two B stages at the start of the op scratch");
constexpr uint32_t kBRowBytes = unit_geom::kBRowBytes;
constexpr uint32_t kTmemAcc = unit_geom::kTmemAcc, kTmemSfa = unit_geom::kTmemSfa,
                   kTmemSfb = unit_geom::kTmemSfb, kTmemSfBank = unit_geom::kTmemSfBank;
static_assert(kTmemAcc + kNPass <= kTmemSfa &&
                  kTmemSfa + uint32_t(kRingSlots) * kTmemSfBank == kTmemSfb &&
                  kTmemSfb + uint32_t(kBStages) * kTmemSfBank == unit_geom::kTmemEnd &&
                  unit_geom::kTmemEnd <= kTcTmemCols,
              "tensor memory: accumulator, four SFA banks, two SFB banks");
// The instruction descriptor of K32 step k with MMA N = n (a multiple of 8 up to kNPass; the
// result's columns are independent of N).
__host__ __device__ constexpr uint32_t idesc_kn(int k, int n) { return unit_geom::idesc_kn(k, n); }
// K-major 128-byte-swizzle shared memory descriptor: start address, LBO unused (1), SBO = 8 rows x
// 128 B, version 1, layout 2 (128-B swizzle). The K32 step k of a page starts at + (k >> 2) x
// kKblkBytes + (k & 3) x 32 B.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024u >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}

// ---- barriers (18, static shared memory of the kernel) ----
// The release of a ring slot and of a B stage by every reader of the page: the four scale-feed
// warps (generic loads of the page's scale bytes) arrive themselves, lane 0 of each after its
// warp's loads, and the page's MMAs release their reads once they completed: a ring slot's empty
// barrier counts 4 + 1 (kRingEmptyArrivals, ia_m3_ring.cuh, the MMA lane's tcgen05.commit of the
// page's MMAs arrives on it directly, pass_mainloop), a B stage's bempty counts 4 + 1 (the same MMA
// lane's tcgen05.commit onto the stage's bempty; no retire lane: a lane that waited mma[slot] for
// the release would be off the ring's release chain, so the MMA lanes could complete two phases of
// a slot's one-parity mma barrier before its wait, and its parity wait could name a later page's
// phase whose MMAs wait for the B stage refill only its own release allows).
constexpr uint32_t kSfFeedWarps = 4;
constexpr uint32_t kBEmptyArrivals = kSfFeedWarps + 1u;
static_assert(
    kRingEmptyArrivals == kSfFeedWarps + 1u,
    "a ring slot's empty barrier: the four scale-feed warps and one release of the page's MMAs");
// Every pass is committed to its acc_full barrier by two MMA lanes (the elected lanes of warps 4
// and 6), each issuing the MMAs of every other page into its own sub-accumulator (pass_mainloop).
constexpr int kMmaLanes = 2; // MMA lanes of a dual pass: whole warps 4 and 6 (an elected lane each)
constexpr uint32_t kAccFullArrivals = uint32_t(kMmaLanes);
// Sub-accumulator i of a dual pass: columns acc_col(accb) + kSubAccStride i .. (a dual pass has at
// most kSubAccStride tokens, the callers' static_assert, so the kMmaLanes sub-accumulators lie
// inside the pass's 128-column accumulator).
constexpr uint32_t kSubAccStride = 32;
static_assert((kMmaLanes == 2 || kMmaLanes == 3) && uint32_t(kMmaLanes) * kSubAccStride <= 128u,
              "the dual pass's sub-accumulators inside one 128-column accumulator");
__device__ __forceinline__ int mma_lane_of_warp(int warp) {
  return warp == 4 ? 0 : (warp == 6 ? 1 : 2);
}
struct Bars {
  uint64_t bfull[kBStages]; // count 1 + tx: the issuing gate lane's arrive.expect_tx, completed by
                            // the stage's three copies
  uint64_t
      bempty[kBStages]; // count kBEmptyArrivals: the four scale-feed warps after their loads of the
                        // stage's scale bytes, and the tcgen05.commit of the stage's page's MMAs
  uint64_t
      sfa[kRingSlots]; // count 4: lane 0 of consumer warps 0..3, the slot's SFA bank is written
  uint64_t sfb[kBStages]; // count 4: the same warps, the stage's SFB bank is written (the passes of
                          // this kernel wait on sfa, whose arrival covers the page's SFB bank)
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs (waited by the scale
                            // feed only, for the slot's previous page: one phase behind, never two)
  uint64_t
      acc_full[2]; // count kAccFullArrivals (2): the tcgen05.commit of each of the two MMA lanes
                   // after the pass's MMAs (the elected lanes of warps 4 and 6, pass_mainloop)
  uint64_t
      acc_free[2]; // count 8: lane 0 of every consumer warp after its epilogue loads (kSplit
                   // without split_all: warps 0..3 load none and arrive after their acc_full wait)
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 18,
              "unit mbarriers: bfull[2] bempty[2] sfa[4] sfb[2] mma[4] acc_full[2] acc_free[2]");
// Barrier i (0 .. kBarCount - 1, the struct order) with its count: one thread per barrier (each
// initializing thread fences its own initialization, mbar_fence_init).
__device__ __forceinline__ void init_bar_i(Bars *b, int i) {
  const uint32_t a = smem_u32(b) + 8u * uint32_t(i);
  const int sfa0 = int(offsetof(Bars, sfa) / 8), mma0 = int(offsetof(Bars, mma) / 8),
            free0 = int(offsetof(Bars, acc_free) / 8);
  const int bempty0 = int(offsetof(Bars, bempty) / 8), full0 = int(offsetof(Bars, acc_full) / 8);
  const uint32_t count =
      (i >= sfa0 && i < mma0)
          ? 4u
          : (i >= free0
                 ? uint32_t(kConsumerWarps)
                 : (i >= full0 ? kAccFullArrivals
                               : (i >= bempty0 && i < bempty0 + kBStages ? kBEmptyArrivals : 1u)));
  static_assert(offsetof(Bars, sfa) == 32 &&
                    offsetof(Bars, sfb) == offsetof(Bars, sfa) + 8 * kRingSlots &&
                    offsetof(Bars, mma) == offsetof(Bars, sfb) + 8 * kBStages &&
                    offsetof(Bars, acc_free) + 16 == sizeof(Bars),
                "init_bar_i: bfull (count 1) / bempty (count kBEmptyArrivals) first, sfa and sfb "
                "(count 4) adjacent, "
                "acc_free (count "
                "kConsumerWarps) last");
  mbar_init(a, count);
}
struct BarAddrs {
  uint32_t s;
  __device__ __forceinline__ uint32_t bfull(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, bfull)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t bempty(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, bempty)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t sfa(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, sfa)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t sfb(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, sfb)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t mma(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, mma)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t acc_full(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, acc_full)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t acc_free(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, acc_free)) + 8u * i;
  }
};
__device__ __forceinline__ BarAddrs bar_addrs(const Bars *b) { return BarAddrs{smem_u32(b)}; }

// ---- B stage geometry ----
// A call of at most kCompactTokens = 32 tokens (one pass of at most 32 tokens, every call of this
// segment's instance) runs its units on eight compact B stages of 32 tokens instead of the two
// 128-token stages, in the same 67,584 bytes: stage s's codes [kblk 2][token 32][128 B] at the B
// stage base + 8 KiB s (K block q at + 4 KiB q), its scale rows [token 32][8 B] at + 64 KiB + 256
// s, every K block 1 KiB aligned for the 128-B swizzle. So every B stage of a PROJ unit (at most 7
// pages) and all but the last two of an OPROJ kh = 0 unit (10 pages) are issued at the gate, and a
// refill (page j + 8) has seven pages of MMAs to land under. The compact stages have their own
// mbarriers (bfull[8] bempty[8] sfb[8] bsf[8] (the stages' scale rows), 256 B at kCBarOff of the op
// scratch), initialized once at the layer kernel's entry (init_compact_bar_i, one per thread) and
// invalidated at the end of OPROJ by producer warp 11 (lane l: barrier l) once the producer warps'
// OPROJ copies are issued, they met at the producer barrier and its lanes 8..15 waited each used
// stage's last bempty phase (phase_oproj); their SFB banks lie at tensor memory columns kTmemSfbC
// .. kTmemSfbC + 63. The MMAs of a compact pass take N = mma_n(the pass width): at least 16, a
// multiple of 8 (the result columns are independent of N). The B stage counts (UnitBState /
// UnitCState::bitem) continue from PROJ into OPROJ on the same barriers. A function of the
// instance's token range (tp7m_policy::kUnitCompact: every unit phase of every call agrees on it).
constexpr int kCompactTokens = 32;
constexpr uint32_t kCStages = 8;
constexpr uint32_t kCKblkPitch = uint32_t(kCompactTokens) * 128u; // 4,096
constexpr uint32_t kCStagePitch = 2u * kCKblkPitch;               // 8,192
constexpr uint32_t kCSfOff = kCStages * kCStagePitch;             // 65,536
constexpr uint32_t kCSfPitch = uint32_t(kCompactTokens) * 8u;     // 256
constexpr uint32_t kTmemSfbC = unit_geom::kTmemSfbC;              // 432
// A dual pass's page j is issued by MMA lane j % kMmaLanes, and a ring slot's full / sfa and a B
// stage's bfull / sfb carry one parity bit: the pages of a pass that share a slot (j, j +
// kRingSlots) or a stage (j, j + the stage count) must be issued by one lane, or the later page's
// lane could pass the barrier one phase early (the slot's or stage's previous codes and scales).
// Two lanes divide the four slots and the two or eight stages; three lanes (warp 7 as well) would
// not, and fail here.
static_assert(int(kRingSlots) % kMmaLanes == 0 && int(kCStages) % kMmaLanes == 0 &&
                  kBStages % kMmaLanes == 0,
              "the pages sharing a ring slot or a B stage are issued by one MMA lane");
constexpr uint32_t kCBarOff = unit_geom::kCBarOff; // 69,632 (op scratch, from the B stage base)
constexpr uint32_t kCBarBytes =
    4u * kCStages * 8u; // bfull, bempty, sfb, bsf (the stage's scale rows)
static_assert(
    kBStageOff == 0 && kCSfOff + kCStages * kCSfPitch == kBStageEnd && kCKblkPitch % 1024u == 0 &&
        kCStagePitch % 1024u == 0 && kCompactTokens <= kNPass,
    "eight compact stages fill the bytes of the two 128-token stages, every K block 1 KiB aligned");
static_assert(kTmemSfbC + kCStages * kTmemSfBank <= kTcTmemCols,
              "the compact SFB banks lie inside the allocation");
static_assert(kCBarOff >= kBStageEnd && kCBarOff % 8u == 0 &&
                  kCBarOff + kCBarBytes <= unit_geom::kStagingOff,
              "the compact stage barriers lie between the B stages and the staging window");
__host__ __device__ constexpr bool compact_call(int n) { return n <= kCompactTokens; }
// The MMA N of a pass of ntok tokens: at least 16, a multiple of 8 (tcgen05.mma kind::mxf8f6f4
// with M = 128 takes N = 8 .. 256 in steps of 8), so 24 tokens (B = 3) run N = 24 with no padding
// columns.
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 7) & ~7; }
static_assert(mma_n(16) == 16 && mma_n(24) == 24 && mma_n(32) == 32,
              "MMA N of the instance's token counts");
template <bool kC> struct BGeo;
template <> struct BGeo<false> {
  static constexpr uint32_t kStages = uint32_t(kBStages), kShift = 1u, kKblkPitch = kKblkBytes;
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes + kPageSfOff;
  }
  __device__ static __forceinline__ uint32_t sfb_col(uint32_t st) {
    return kTmemSfb + st * kTmemSfBank;
  }
  __device__ static __forceinline__ uint32_t bfull(const BarAddrs &bars, uint32_t, uint32_t st) {
    return bars.bfull(st);
  }
  __device__ static __forceinline__ uint32_t bempty(const BarAddrs &bars, uint32_t, uint32_t st) {
    return bars.bempty(st);
  }
  __device__ static __forceinline__ uint32_t sfb(const BarAddrs &bars, uint32_t, uint32_t st) {
    return bars.sfb(st);
  }
  __device__ static __forceinline__ uint32_t bsf(const BarAddrs &bars, uint32_t, uint32_t st) {
    return bars.bfull(st); // two-stage B: the scale rows come with the codes (one barrier)
  }
};
template <> struct BGeo<true> {
  static constexpr uint32_t kStages = kCStages, kShift = 3u, kKblkPitch = kCKblkPitch;
  static_assert((1u << kShift) == kStages, "stage = bitem mod kStages, use = bitem / kStages");
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kCStagePitch;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return b + kCSfOff + st * kCSfPitch;
  }
  __device__ static __forceinline__ uint32_t sfb_col(uint32_t st) {
    return kTmemSfbC + st * kTmemSfBank;
  }
  __device__ static __forceinline__ uint32_t bfull(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * st;
  }
  __device__ static __forceinline__ uint32_t bempty(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (kCStages + st);
  }
  __device__ static __forceinline__ uint32_t sfb(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (2u * kCStages + st);
  }
  // the stage's scale rows landed (count 1, its expected bytes the rows' 8 B each; issue_b copies
  // them first)
  __device__ static __forceinline__ uint32_t bsf(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (3u * kCStages + st);
  }
};
// Compact barrier i (0 .. 4 kCStages - 1: bfull, bempty, sfb, bsf) with its count (bfull 1 + tx,
// bempty kBEmptyArrivals, sfb 4, bsf 1 + tx): one thread per barrier (each initializing thread
// fences its own initialization).
__device__ __forceinline__ void init_compact_bar_i(uint32_t bstage_s, int i) {
  mbar_init(bstage_s + kCBarOff + 8u * uint32_t(i),
            i >= int(3u * kCStages)
                ? 1u
                : (i >= int(2u * kCStages) ? 4u : (i >= int(kCStages) ? kBEmptyArrivals : 1u)));
}

// ---- the token image of a pass ----
struct BImage {
  const uint8_t *codes; // [kblk][ncap][128 B], 16-B chunk c of token t at chunk c ^ (t & 7)
  const uint8_t *sf;    // [page][ncap][8 B]
  int ncap;             // token capacity of the image (row pitch of a K block)
  int kpage0;           // image page of the unit's first page
  int tok0, ntok; // the pass's tokens: tok0 a multiple of 8 (the swizzle phase of the stage rows =
                  // the image's), ntok a multiple of 8, <= kNPass
};

// ---- producer side ----
struct UnitBState {
  uint32_t bitem; // B stages filled so far by this CTA
};
// All four producer warps: pages j0 .. j1 - 1 of the unit (weights page j at pages + j x
// kPageBytes) through the ring, one bulk copy per page.
__device__ __forceinline__ void produce_a(Producer &prod, const uint8_t *pages, int j0, int j1) {
#pragma unroll 1
  for (int j = j0; j < j1; ++j)
    prod.page(pages + size_t(j) * kPageBytes, kPageBytes);
}
// One thread (a gate lane of produce_pass): the B stage of page j of the pass (the stage is free
// once its previous page's readers released it: the four scale-feed warps and the commit of that
// page's MMAs). The calling thread has made the image rows visible to the async proxy itself
// (operand_fence after its own acquire of the image's counter).
template <bool kC>
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j) {
  using G = BGeo<kC>;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), use = bs.bitem >> G::kShift;
  mbar_wait(G::bempty(bars, bstage_s, stage), (use & 1u) ^ 1u);
  const uint32_t full = G::bfull(bars, bstage_s, stage), dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
  if constexpr (kC) {
    // the stage's scale rows first, on their own barrier (the scale feed reads only them), then its
    // codes
    const uint32_t sfbar = G::bsf(bars, bstage_s, stage);
    mbar_arrive_expect_tx(sfbar, rows * 8u);
    bulk_g2s(G::sf(bstage_s, stage),
             img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u, sfbar);
    mbar_arrive_expect_tx(full, rows * 256u);
  } else {
    mbar_arrive_expect_tx(full, rows * kBRowBytes);
  }
#pragma unroll
  for (int q = 0; q < 2; ++q)
    bulk_g2s(dst + uint32_t(q) * G::kKblkPitch,
             img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
             rows * 128u, full);
  if constexpr (!kC)
    bulk_g2s(G::sf(bstage_s, stage),
             img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u, full);
  ++bs.bitem;
}
// issue_b at an explicit B stage count (bitem; the caller keeps UnitBState): the same barrier wait,
// expected bytes and copies as issue_b for the count bitem.
template <bool kC>
__device__ __forceinline__ void issue_b_at(const BarAddrs &bars, uint32_t bstage_s, uint32_t bitem,
                                           const BImage &img, int j) {
  UnitBState s{bitem};
  issue_b<kC>(bars, bstage_s, s, img, j);
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// The gate wait of a gate lane (produce_pass's gate(): the X-ready gate of PROJ, the O-image gate
// of OPROJ) with the CTA's gate flag (flag_s, a static shared word: 0 until a gate lane of the CTA
// saw the gate's counter reached, then 1 for the rest of the call). Each poll round the lane first
// reads the flag (ld.acquire.cta) and leaves if it is set; else it makes one relaxed load of the
// counter word and, once that load shows the counter reached, makes fence.acquire.gpu (with the
// relaxed load: its acquire of the counter's releases) and sets the flag by st.release.cta; else it
// pauses 20 ns and polls again. A lane whose ld.acquire.cta reads the flag set synchronizes with a
// setting lane's release, which follows that lane's acquire of the counter in program order, so
// the counter's releases (and the image stores before them) happen before the lane's later
// operations. In particular a lane that first waits the gate in a later pass of its CTA (a CTA
// whose first PROJ unit is a 2-page tail unit: the main unit's gate lanes 2 .. 6) leaves at its
// first flag read instead of after one more poll round trip on the counter. Every lane, whichever
// way it left, then makes operand_fence (fence.acquire.gpu + fence.proxy.async.global) before its
// own bulk copies of the image, then issues its own B stages. Liveness: the flag is set only by a
// lane that saw the counter reached, and a lane that never reads it set sees the counter itself
// (monotonic, released by other CTAs' work that never waits on this one), so every lane leaves.
__device__ __forceinline__ void gate_wait(uint32_t flag_s, const uint32_t *word, uint32_t target) {
#pragma unroll 1
  for (;;) {
    if (lds_acquire_cta(flag_s) != 0u)
      break;
    if (counter_reached(ld_relaxed_gpu(word), target)) {
      fence_acquire_gpu();
      sts_release_cta(flag_s, 1u);
      break;
    }
    __nanosleep(20);
  }
  operand_fence();
}
// All four producer warps, one pass: pages `prefetched` .. npages - 1 of the unit through the ring,
// the B stages: the first kAhead (2 default, 8 compact) at the gate, stage i + 4 l by lane 2 + l (l
// < 2) of producer warp i (ptid 32 i + 2 + l; one stage per lane), each of which runs gate() itself
// (its own poll of the image's counter and operand_fence: an acquire and the async-proxy fence on
// the issuing thread), then (ptid 34, a gate lane) B_{j + 2} right after page j + prefetched
// entered the ring (both wait for the MMAs of page j: the slot of page j + prefetched is freed by
// them when prefetched = kRingSlots, the B stage of page j + 2 by them always; a B fill never
// precedes the arrival on a page the MMAs it waits for depend on, so there is no cycle for any
// prefetched >= 0). Pages 0 .. prefetched - 1 were issued by the caller (produce_a) ahead of the
// pass; prefetched >= 2 keeps the scale feed of page j + prefetched from waiting for the retirement
// of page j. prefetched <= npages: the consumers take exactly npages ring items per pass, so a
// caller that issued more pages than the unit has (a 2-page unit after a 4-page prefetch)
// desynchronizes the ring and hangs. Compact stages (kC): every stage of the pass up to eight at
// the gate, then B_{j + 8} right after page j + prefetched entered the ring (it waits for the MMAs
// of page j, the previous use of its stage; the same argument excludes a cycle).
template <bool kC = false, class Gate>
__device__ __forceinline__ void produce_pass(Producer &prod, UnitBState &bs, const BarAddrs &bars,
                                             uint32_t bstage_s, const uint8_t *pages, int npages,
                                             int prefetched, const BImage &img, Gate &&gate) {
  constexpr int kAhead = int(BGeo<kC>::kStages); // B stages issued at the gate
  // the gate lanes are lanes kGateLane0 .. kGateLane0 + 1 = 2, 3 of the producer warps and the B
  // refill lane ptid 34 (warp 1's first gate lane), not lane 0: lane 0 issues the warp's ring page
  // copies, and a gate's acquire and async-proxy fences on that lane would wait for its own bulk
  // copies (the unit's pre-gate pages, still in flight when an early gate opens)
  constexpr int kGateLane0 = 2;
  const bool b_lane = prod.ptid == 32 + kGateLane0;
  // the B stages issued at the gate, one per gate lane: lane kGateLane0 + l of producer warp i
  // (ptid 32 i + 2 + l) passes the gate itself (the image's readiness and the operand fence: its
  // own acquire and async-proxy fence) and issues the stage of page i + kGateLanes l (B stage count
  // bitem + i + kGateLanes l), so that the stages' copies leave from as many threads at once (lane
  // 0 of warp i pages i and i + 4 in turn); the refills of pages kAhead .. stay with ptid 34. Every
  // producer thread advances its B stage count by npages at the pass end.
  const uint32_t bitem0 = bs.bitem;
  constexpr int kGateLanes = kProducerThreads / 32; // producer warps
  constexpr int kGateLanesPerWarp = 2; // lanes kGateLane0, kGateLane0 + 1 of each producer warp
  static_assert(kAhead <= kGateLanes * kGateLanesPerWarp,
                "every gate-time B stage has its own gate lane");
  {
    const int bl = (prod.ptid & 31) - kGateLane0;
    const int bi = bl >= 0 && bl < kGateLanesPerWarp ? (prod.ptid >> 5) + kGateLanes * bl : -1;
    if (bi >= 0 && bi < npages && bi < kAhead) {
      gate();
      issue_b_at<kC>(bars, bstage_s, bitem0 + uint32_t(bi), img, bi);
    }
    // the warp's page copies (lane 0, Producer::page) follow its gate lanes' passes, so a unit's
    // pages past its pre-gate ones leave after the gate
    __syncwarp();
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (j + prefetched < npages)
      prod.page(pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    if (b_lane && j + kAhead < npages)
      issue_b_at<kC>(bars, bstage_s, bitem0 + uint32_t(j + kAhead), img, j + kAhead);
  }
  // only the copying lane of a page waits the ring's empty phase (Producer::page); the other
  // lanes leave the pass without waiting for it (the producer warps without a gate lane wait
  // for X-ready in phase_proj instead, so no producer warp starts its next role ahead of the gate)
  bs.bitem = bitem0 + uint32_t(npages);
}

// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
  uint32_t pass; // passes on the accumulator barriers (pass_mainloop) completed so far by this CTA:
                 // the parity of acc_full / acc_free
  uint32_t ph; // bit s: parity of the next mma / sfa phase of ring slot s (unit pages the slot has
               // held, mod 2)
};
// The eight MMAs of one page: ring slot page_s, B stage stage_s, banks sfa / sfb; first = the
// pass's first page (its first MMA overwrites the accumulator). The eight tcgen05.mma of the page
// leave from one asm block, every K32 step's operands formed inside it from the step-0 values
// (descriptor start address + the step's K offset >> 4, the instruction descriptor's scale-factor
// ids + (k & 3), the scale banks + 4 (k >> 2)): the operand values of eight separate MMAs, one per
// K32 step. The whole calling warp executes it (converged: elect.sync), one elected lane issues
// the MMAs, so that the operands stay warp-uniform for the tensor core issue.
template <bool kC = false>
__device__ __forceinline__ void issue_page(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                           uint32_t sfa, uint32_t sfb, bool first,
                                           int nmma = kNPass, uint32_t acc_col = kTmemAcc) {
  // The operands' sources from lane 0 (__shfl_sync over the converged MMA warp, the only caller:
  // every lane computed the same warp-uniform values), so that the compiler keeps the issue block's
  // operands in uniform registers: one R2UR per source instead of an elected R2UR.BROADCAST of
  // every operand of every MMA, which keeps the page's issue block short (the shuffled values are
  // every lane's own).
  const uint32_t acc = __shfl_sync(0xffffffffu, tmem + acc_col, 0);
  page_s = __shfl_sync(0xffffffffu, page_s, 0);
  stage_s = __shfl_sync(0xffffffffu, stage_s, 0);
  sfa = __shfl_sync(0xffffffffu, sfa, 0);
  sfb = __shfl_sync(0xffffffffu, sfb, 0);
  static_assert(kKSteps == 8 && kKblkBytes == 16384u,
                "eight K32 steps per page, two 16-KiB K blocks");
  const uint64_t a0 = desc_sw128(page_s), b0 = desc_sw128(stage_s);
  // the B stage's K-step offsets >> 4 (descriptor units): (k >> 2) kKblkPitch + (k & 3) 32
  constexpr uint64_t kBp = uint64_t(BGeo<kC>::kKblkPitch >> 4);
  const uint64_t ob1 = 2, ob2 = 4, ob3 = 6, ob4 = kBp, ob5 = kBp + 2, ob6 = kBp + 4, ob7 = kBp + 6;
  asm volatile(
      "{\n\t.reg .pred p0, p1, e;\n\t.reg .b64 a, b;\n\t.reg .b32 i, sa, sb;\n\t"
      "elect.sync _|e, 0xffffffff;\n\t"
      "setp.ne.b32 p0, %6, 0;\n\tsetp.eq.u32 p1, 0, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p0;\n\t"
      "add.s64 a, %1, 2;\n\tadd.s64 b, %2, %7;\n\tadd.u32 i, %3, 536870928;\n\tadd.u32 sa, %4, "
      "0;\n\tadd.u32 sb, %5, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 4;\n\tadd.s64 b, %2, %8;\n\tadd.u32 i, %3, 1073741856;\n\tadd.u32 sa, %4, "
      "0;\n\tadd.u32 sb, %5, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 6;\n\tadd.s64 b, %2, %9;\n\tadd.u32 i, %3, 1610612784;\n\tadd.u32 sa, %4, "
      "0;\n\tadd.u32 sb, %5, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 1024;\n\tadd.s64 b, %2, %10;\n\tadd.u32 i, %3, 0;\n\tadd.u32 sa, %4, "
      "4;\n\tadd.u32 sb, %5, 4;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 1026;\n\tadd.s64 b, %2, %11;\n\tadd.u32 i, %3, 536870928;\n\tadd.u32 sa, %4, "
      "4;\n\tadd.u32 sb, %5, 4;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 1028;\n\tadd.s64 b, %2, %12;\n\tadd.u32 i, %3, 1073741856;\n\tadd.u32 sa, "
      "%4, 4;\n\tadd.u32 sb, %5, 4;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "add.s64 a, %1, 1030;\n\tadd.s64 b, %2, %13;\n\tadd.u32 i, %3, 1610612784;\n\tadd.u32 sa, "
      "%4, 4;\n\tadd.u32 sb, %5, 4;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [sa], [sb], p1;\n\t"
      "}" ::"r"(acc),
      "l"(a0), "l"(b0), "r"(idesc_kn(0, nmma)), "r"(sfa), "r"(sfb), "r"(uint32_t(!first)), "l"(ob1),
      "l"(ob2), "l"(ob3), "l"(ob4), "l"(ob5), "l"(ob6), "l"(ob7)
      : "memory");
}
// All 256 consumer threads: the main loop of one pass of a unit of npages pages (scale feed, MMAs
// and their commits; no retire lane), then the wait for the pass's accumulator; the state is
// advanced to the pass end (the caller runs the epilogue and arrives acc_free). Returns the
// accumulator barrier index of the pass. The scale-feed warps wait by tc_bar_wait
// (mbarrier.try_wait without a software back-off: the slot cycle latency, copy -> scales -> MMAs ->
// refill, bounds the page rate, so the lanes on that chain do not sleep; the MMAs' commits release
// the ring slot and the B stage themselves, there is no retire lane). Two accumulators: pass p
// accumulates into acc_col(p & 1) (TMEM [0, 128) or [128, 256)), so the MMAs of pass p + 1 do not
// wait for the epilogue of pass p. kSplit (passes of at most 32 tokens whose epilogue runs on
// warps 4..7, consume_pass): the scale-feed warps 0..3 skip the epilogue and go on to the next
// pass's scale feed once the pass's accumulator is complete. Every consumer warp waits for acc_full
// of its pass before it arrives on acc_free: that is the back-pressure that keeps a warp's arrival
// for pass p + 2 (the same barrier) behind the completion of pass p's phase (pass p
// + 2's MMAs wait for it), so a fast warp group can never lap a slow one on the acc_free phases.
__device__ __forceinline__ uint32_t acc_col(uint32_t accb) {
  return kTmemAcc + accb * uint32_t(kNPass);
}
static_assert(kTmemAcc + 2u * uint32_t(kNPass) <= kTmemSfa &&
                  unit_geom::kTmemAcc1 == kTmemAcc + uint32_t(kNPass),
              "two accumulators below the scale banks");
// No work before the accumulator wait (pass_mainloop's default hook).
struct NoAccHook {
  __device__ __forceinline__ void operator()() const {}
};
// before (every consumer warp): work that does not read the accumulator, run after the warp's main
// loop roles and before its acc_full wait (e.g. an epilogue's global loads, overlapping the pass's
// last MMAs).
template <bool kC = false, bool kSplit = false, class Before = NoAccHook>
__device__ __forceinline__ uint32_t pass_mainloop(Consumer &cons, UnitCState &cs,
                                                  const BarAddrs &bars, uint32_t bstage_s,
                                                  uint32_t tmem, int npages, int lane, int warp,
                                                  int nmma = kNPass, Before before = Before{}) {
  using G = BGeo<kC>;

  const uint32_t item0 = cons.item, bitem0 = cs.bitem;
  uint32_t ph = cs.ph;
  const uint32_t pass = cs.pass, accb = pass & 1u, acc_par = (pass >> 1) & 1u;
  if (warp < 4) {
    // scale factors: lane quarter = warp
    const uint32_t quarter = uint32_t(warp * 32) << 16;
#pragma unroll 1
    for (int j = 0; j < npages; ++j) {
      const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
      const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & (G::kStages - 1u),
                     use = bitem >> G::kShift;
      const uint32_t par = (ph >> slot) & 1u;
      tc_bar_wait(cons.ring.sf_s + slot * 8u, (item >> 2) & 1u); // the page's scale rows landed
      tc_bar_wait(bars.mma(slot), par ^ 1u); // the slot's previous page retired its bank
      tc_bar_wait(kC ? G::bsf(bars, bstage_s, stage) : G::bfull(bars, bstage_s, stage),
                  use & 1u); // its scale rows (compact) / the B stage landed
      tc_bar_wait(G::bempty(bars, bstage_s, stage),
                  (use & 1u) ^ 1u); // the stage's previous page retired its bank
      tc_fence_after();
      const uint32_t sa = cons.ring.ring_s + slot * kRingSlotBytes + kPageSfOff;
      const uint32_t sb = G::sf(bstage_s, stage);
      uint32_t va[8], vb[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 xa = lds_64(sa + uint32_t(32 * c + lane) * 8u);
        // a compact stage holds the scales of kCompactTokens = 32 tokens: the columns of tokens
        // 32.. are not read (MMA N <= 32)
        const uint2 xb = (kC && 32 * c >= kCompactTokens)
                             ? make_uint2(0u, 0u)
                             : lds_64(sb + uint32_t(32 * c + lane) * 8u);
        va[c] = xa.x;
        va[4 + c] = xa.y;
        vb[c] = xb.x;
        vb[4 + c] = xb.y;
      }
      tmem_st_x8(tmem + quarter + kTmemSfa + slot * kTmemSfBank, va);
      tmem_st_x8(tmem + quarter + G::sfb_col(stage), vb);
      tc_st_wait();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        // one arrival for both banks of the page: the warp's SFA and SFB tcgen05.st completed
        // together (one wait::st, then the before-sync fence and __syncwarp above), so the MMA
        // lane's wait of sfa[slot] covers the page's SFB bank as well
        mbar_arrive(bars.sfa(slot));
        // this warp's loads of the page's scale bytes are done: its release of the ring slot and of
        // the B stage
        mbar_arrive(cons.ring.empty_s + slot * 8u);
        mbar_arrive(G::bempty(bars, bstage_s, stage));
      }
      ph ^= 1u << slot;
    }
  } else if (warp == 4 || warp == 6 || (kMmaLanes > 2 && warp == 7)) {
    {
      // each MMA lane is a whole warp (warp 4, warp 6): every lane runs the waits and forms the
      // operands, one elected lane issues each MMA and commit (issue_page, tc_commit_elect);
      // elect.sync over the full mask elects the same lane every time (PTX ISA: "the same leader
      // thread is elected for the same membermask every time"), so a page's MMAs and the commit
      // that tracks them leave from one thread. Two MMA lanes, warp 4 (parity 0) and warp 6
      // (parity 1): page j is issued by the lane of parity j % kMmaLanes into sub-accumulator j %
      // kMmaLanes (columns acc_col(accb) + kSubAccStride x the parity .., each sub-accumulator's
      // first page overwriting it), so that two MMA lanes feed the tensor cores. Both lanes track
      // every page's slot
      // parity and commit the pass to acc_full (count kMmaLanes). The pages of a pass that share a
      // ring slot (j, j + kRingSlots) or a B stage (j, j + the stage count) fall on one lane
      // (static_assert after kCStages), so a lane waits a slot's full / sfa or a stage's bfull /
      // sfb (one parity bit each) only after it passed that barrier's previous phase of the pass
      // itself; across passes every lane first waits the previous pass's acc_full (all of its MMAs,
      // hence every phase of its pages).
      const uint32_t par_mine = uint32_t(mma_lane_of_warp(warp));
      // Two accumulators: pass p overwrites accumulator p & 1, so its first MMA waits until every
      // consumer warp read pass p - 2 (the previous pass on that accumulator) out: acc_free of pass
      // p - 2, barrier p & 1, its completion number (p - 2) >> 1.
      if (pass > 1u)
        mbar_wait(bars.acc_free(accb), ((pass - 2u) >> 1) & 1u);
      tc_fence_after();
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        if (uint32_t(j) % uint32_t(kMmaLanes) == par_mine) {
          const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & (G::kStages - 1u),
                         use = bitem >> G::kShift;
          mbar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
          mbar_wait(bars.sfa(slot), (ph >> slot) & 1u); // the page's SFA and SFB banks
          mbar_wait(G::bfull(bars, bstage_s, stage), use & 1u);
          tc_fence_after();
          // sub-accumulator j % kMmaLanes, overwritten by its first page (j < kMmaLanes)
          const uint32_t col = acc_col(accb) + kSubAccStride * par_mine;
          issue_page<kC>(tmem, cons.ring.ring_s + slot * kRingSlotBytes, G::codes(bstage_s, stage),
                         tmem + kTmemSfa + slot * kTmemSfBank, tmem + G::sfb_col(stage),
                         j < kMmaLanes, nmma, col);
          // the page's MMAs release its ring slot and its B stage themselves (the commits arrive on
          // the slot's empty barrier and on the stage's bempty once they completed: the producers'
          // refill of the slot, and of the stage, follows the MMAs' reads without a relay lane),
          // then mma[slot] (the scale feed's SFA bank reuse); every commit from the elected lane
          // that issued the page's MMAs
          tc_commit_elect(cons.ring.empty_s + slot * 8u);
          tc_commit_elect(G::bempty(bars, bstage_s, stage));
          tc_commit_elect(bars.mma(slot));
        }
        ph ^= 1u << slot;
      }
      tc_commit_elect(bars.acc_full(accb));
    }
    __syncwarp();
  }
  // (no retire lane: each page's B stage is released by the scale-feed warps' arrivals (their
  // generic loads of the stage's scale bytes) and by the commit of the page's MMAs (their reads of
  // the stage's codes), as its ring slot is.) Every warp ends with the same final slot parities
  // (the scale-feed and MMA loops flip the same bits).
  if (warp >= 4) {
    ph = cs.ph;
#pragma unroll 1
    for (int j = 0; j < npages; ++j)
      ph ^= 1u << ((item0 + uint32_t(j)) & (kRingSlots - 1));
  }
  before();
  tc_bar_wait(bars.acc_full(accb), acc_par);
  tc_fence_after();
  cons.item = item0 + uint32_t(npages);
  cs.bitem = bitem0 + uint32_t(npages);
  cs.pass = pass + 1u;
  cs.ph = ph;
  return accb;
}
// The end of a pass's epilogue on every consumer warp: the accumulator may be overwritten by the
// next pass.
__device__ __forceinline__ void pass_acc_release(const BarAddrs &bars, uint32_t accb, int lane) {
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(bars.acc_free(accb));
}
// All 256 consumer threads, one pass of a unit of npages pages over ntok tokens with the register
// epilogue: epi(row, tok0, n, v) is called per (weight row, 32-token chunk) with the chunk's n <=
// 32 result columns v[0 .. n) (tokens tok0 .. tok0 + n - 1 of the pass), on every consumer warp
// (warp w: rows 32 (w & 3) + lane, chunks of the tokens 64 (w >> 2) ..). cons.item and the state
// advance by the pass. kC: the compact B stages (the MMA N = mma_n(ntok) instead of nmma). kSplit
// (ntok <= 32, the PROJ units): without split_all the epilogue runs on warps 4..7 alone (warp w:
// lane quarter w & 3, tokens 0..31); warps 0..3 read nothing of the accumulator: once the pass's
// acc_full completed they arrive on acc_free and leave for the next pass's scale feed. With
// split_all (the CTA's last PROJ unit) both warp halves load their half-pass chunk (half_tok0 /
// half_tok_n), as the non-split compact form below (the OPROJ kh = 1 units). Every consumer warp
// arrives on acc_free (pass_acc_release). The sub-accumulators a pass of npages pages writes:
// min(kMmaLanes, npages) (sub-accumulator i holds the pages j = i mod kMmaLanes).
__device__ __forceinline__ int pass_subs(int npages) {
  return npages < kMmaLanes ? npages : kMmaLanes;
}
// One warp: the 32 accumulator columns at taddr (this warp's lane quarter) into v, the nsub
// (pass_subs) sub-accumulators (columns + kSubAccStride i) loaded behind one tcgen05.wait::ld and
// summed in sub-accumulator order with round-to-nearest, ((s0 + s1) + s2); only the
// sub-accumulators the pass wrote are read.
__device__ __forceinline__ void ld_pass_sum(uint32_t taddr, int nsub, float (&v)[32]) {
  tmem_ld_x32(taddr, v);
  if (nsub >= 2) { // warp-uniform
    float v1[32];
    tmem_ld_x32(taddr + kSubAccStride, v1);
    if (kMmaLanes > 2 && nsub >= 3) {
      float v2[32];
      tmem_ld_x32(taddr + 2u * kSubAccStride, v2);
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 s =
            fadd2_rn(fadd2_rn(make_float2(v[i], v[i + 1]), make_float2(v1[i], v1[i + 1])),
                     make_float2(v2[i], v2[i + 1]));
        v[i] = s.x;
        v[i + 1] = s.y;
      }
    } else {
      tc_ld_wait();
      // the sub-accumulator sum as packed add.rn.f32x2 pairs (each element the scalar __fadd_rn bit
      // for bit)
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 s = fadd2_rn(make_float2(v[i], v[i + 1]), make_float2(v1[i], v1[i + 1]));
        v[i] = s.x;
        v[i + 1] = s.y;
      }
    }
  } else {
    tc_ld_wait();
  }
}
// The half-pass epilogue chunk of a compact pass of at most 32 tokens (the register epilogues of
// the OPROJ units): consumer warps w and w + 4 read the same lane quarter (rows 32 (w & 3) + lane),
// warp half h = w >> 2 takes tokens half_tok0(h, ntok) .. + half_tok_n(h, ntok) - 1 (8 + 8 at 16
// tokens, 16 + 8 at 24, 16 + 16 at 32), so all eight warps load, add and stage (with 32-token
// chunks per warp half, warps 4..7 would hold no token of such a pass). Column offsets are
// multiples of 8; the values per (row, token) do not depend on the split.
__device__ __forceinline__ int half_tok_span(int ntok) { return ntok <= 16 ? 8 : 16; }
__device__ __forceinline__ int half_tok0(int h, int ntok) { return h * half_tok_span(ntok); }
__device__ __forceinline__ int half_tok_n(int h, int ntok) {
  const int t0 = half_tok0(h, ntok), span = half_tok_span(ntok);
  return ntok - t0 <= 0 ? 0 : (ntok - t0 < span ? ntok - t0 : span);
}
// ld_pass_sum over 16 columns (v[0 .. 15]; v[16 .. 31] are left unset: the caller passes n <= 16),
// the nsub sub-accumulators behind one tcgen05.wait::ld, summed in sub-accumulator order
// (add.rn.f32x2 pairs: the same values)
__device__ __forceinline__ void ld_pass_sum16(uint32_t taddr, int nsub, float (&v)[32]) {
  float a[16];
  tmem_ld_x16(taddr, a);
  if (nsub >= 2) { // warp-uniform
    float a1[16];
    tmem_ld_x16(taddr + kSubAccStride, a1);
    if (kMmaLanes > 2 && nsub >= 3) {
      float a2[16];
      tmem_ld_x16(taddr + 2u * kSubAccStride, a2);
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float2 r =
            fadd2_rn(fadd2_rn(make_float2(a[i], a[i + 1]), make_float2(a1[i], a1[i + 1])),
                     make_float2(a2[i], a2[i + 1]));
        v[i] = r.x;
        v[i + 1] = r.y;
      }
    } else {
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float2 r = fadd2_rn(make_float2(a[i], a[i + 1]), make_float2(a1[i], a1[i + 1]));
        v[i] = r.x;
        v[i + 1] = r.y;
      }
    }
  } else {
    tc_ld_wait();
#pragma unroll
    for (int i = 0; i < 16; ++i)
      v[i] = a[i];
  }
#pragma unroll
  for (int i = 16; i < 32; ++i)
    v[i] = 0.f;
}
// The pass's pages rotate over kMmaLanes MMA lanes and as many sub-accumulators (pass_mainloop);
// each value is their round-to-nearest sum (ld_pass_sum) before epi. split_all
// (kSplit): the CTA's last unit of the phase, whose warps 0..3 have no next pass to feed: both warp
// halves take a half-pass chunk (half_tok0 / half_tok_n) instead of warps 4..7 the whole pass; the
// caller's barrier after the epilogue then covers all eight warps.
template <bool kC = false, bool kSplit = false, class Epi>
__device__ __forceinline__ void consume_pass(Consumer &cons, UnitCState &cs, const BarAddrs &bars,
                                             uint32_t bstage_s, uint32_t tmem, int npages, int ntok,
                                             Epi &&epi, int lane, int warp, int nmma = kNPass,
                                             bool split_all = false) {
  const uint32_t accb = pass_mainloop<kC, kSplit>(cons, cs, bars, bstage_s, tmem, npages, lane,
                                                  warp, kC ? mma_n(ntok) : nmma);
  if constexpr (kSplit) {
    if (split_all && kC) { // every warp, its half-pass chunk (ntok <= 32: kSplit)
      const int h = warp >> 2, tok0 = half_tok0(h, ntok), n = half_tok_n(h, ntok);
      if (n > 0) { // warp-uniform
        const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + acc_col(accb);
        float v[32];
        ld_pass_sum16(acc_s + uint32_t(tok0), pass_subs(npages), v);
        epi(32 * (warp & 3) + lane, tok0, n, v);
      }
    } else if (warp >= 4) {
      const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + acc_col(accb);
      float v[32];
      ld_pass_sum(acc_s, pass_subs(npages), v);
      epi(32 * (warp & 3) + lane, 0, ntok < 32 ? ntok : 32, v);
    }
    pass_acc_release(bars, accb, lane);
    return;
  }
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + acc_col(accb);
  const int row = 32 * (warp & 3) + lane;
  if (kC) { // both warp halves, half_tok_n(h) <= 16 tokens each (the same values); kC implies ntok
            // <= 32 (every compact call is one pass of at most 32 tokens)
    const int h = warp >> 2, tok0 = half_tok0(h, ntok), n = half_tok_n(h, ntok);
    if (n > 0) { // warp-uniform
      float v[32];
      ld_pass_sum16(acc_s + uint32_t(tok0), pass_subs(npages), v);
      epi(row, tok0, n, v);
    }
    pass_acc_release(bars, accb, lane);
    return;
  }
#pragma unroll 1
  for (int c = 0; c < 2; ++c) {
    const int tok0 = 64 * (warp >> 2) + 32 * c;
    if (tok0 < ntok) { // warp-uniform
      float v[32];
      ld_pass_sum(acc_s + uint32_t(tok0), pass_subs(npages), v);
      epi(row, tok0, min(32, ntok - tok0), v);
    }
  }
  pass_acc_release(bars, accb, lane);
}
// The bf16 staging image of the staged epilogues: token-major [64 tokens][128 rows] bf16 (16 KiB at
// staging_s, 16-B aligned), one 64-token group at a time; rec(tok0 = 64 g, n = the group's tokens,
// staging_s, tid) runs on all 256 consumer threads between two consumer barriers (token tok0 + t of
// the group at staging_s + 256 t, row r at + 2 r).
constexpr uint32_t kStageGroup = unit_geom::kStagingTokens,
                   kStagingBytes = unit_geom::kStagingBytes; // 16,384
static_assert(kStageGroup == 64 && kStagingBytes == kStageGroup * uint32_t(kTile) * 2u,
              "bf16 staging [64][128]");
// One consumer warp: the 32 values v of tokens tok0 .. tok0 + 31 of the pass (row `row`), rounded
// to bf16 (cvt.rn, the rounding of the layer's records), into the staging rows of group g.
__device__ __forceinline__ void stage_bf16_chunk(uint32_t staging_s, int g, int tok0, int ntok,
                                                 int row, const float (&v)[32]) {
  const uint32_t dst = staging_s + uint32_t(tok0 - g * int(kStageGroup)) * (uint32_t(kTile) * 2u) +
                       uint32_t(row) * 2u;
#pragma unroll
  for (int i = 0; i < 32; ++i)
    if (tok0 + i < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                   "h"(f32_to_bf16_bits(v[i]))
                   : "memory");
}
// stage_bf16_chunk of the chunk's first n tokens only (the half-pass chunks, n <= 16)
__device__ __forceinline__ void stage_bf16_chunk_n(uint32_t staging_s, int g, int tok0, int n,
                                                   int row, const float (&v)[32]) {
  const uint32_t dst = staging_s + uint32_t(tok0 - g * int(kStageGroup)) * (uint32_t(kTile) * 2u) +
                       uint32_t(row) * 2u;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < n)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                   "h"(f32_to_bf16_bits(v[i]))
                   : "memory");
}
// The same pass with the staged epilogue: warp w loads the chunk of tokens 64 g + 32 (w >> 2) ..
// for its lane quarter's rows, pre(row, tok0, n, v) may change the FP32 values in place (the OPROJ
// K half 0 adds the K half 1 partial), the values are stored rounded, a consumer barrier, rec, a
// second barrier frees the staging.
template <bool kC = false, class Pre, class Rec, class Before = NoAccHook>
__device__ __forceinline__ void
consume_pass_staged_pre(Consumer &cons, UnitCState &cs, const BarAddrs &bars, uint32_t bstage_s,
                        uint32_t tmem, int npages, int ntok, uint32_t staging_s, Pre &&pre,
                        Rec &&rec, int tid, int lane, int warp, Before before = Before{}) {
  const uint32_t accb = pass_mainloop<kC, false, Before>(
      cons, cs, bars, bstage_s, tmem, npages, lane, warp, kC ? mma_n(ntok) : kNPass, before);
  // the pass's sub-accumulators summed (ld_pass_sum)
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + acc_col(accb);
  const int row = 32 * (warp & 3) + lane;
  if (kC) { // kC implies ntok <= 32 (see consume_pass)
    // both warp halves, half_tok_n(h) <= 16 tokens each (group 0 only): the same values staged at
    // the same bytes; the record hook and its two consumer barriers as below
    const int h = warp >> 2, tok0 = half_tok0(h, ntok), n = half_tok_n(h, ntok);
    if (n > 0) { // warp-uniform
      float v[32];
      ld_pass_sum16(acc_s + uint32_t(tok0), pass_subs(npages), v);
      pre(row, tok0, n, v);
      stage_bf16_chunk_n(staging_s, 0, tok0, n, row, v);
    }
    consumer_sync();
    rec(0, ntok, staging_s, tid);
    consumer_sync();
    pass_acc_release(bars, accb, lane);
    return;
  }
#pragma unroll 1
  for (int g = 0; g * int(kStageGroup) < ntok; ++g) {
    const int tok0 = g * int(kStageGroup) + 32 * (warp >> 2);
    if (tok0 < ntok) { // warp-uniform
      float v[32];
      ld_pass_sum(acc_s + uint32_t(tok0), pass_subs(npages), v);
      pre(row, tok0, min(32, ntok - tok0), v);
      stage_bf16_chunk(staging_s, g, tok0, ntok, row, v);
    }
    consumer_sync();
    rec(g * int(kStageGroup), min(int(kStageGroup), ntok - g * int(kStageGroup)), staging_s, tid);
    consumer_sync();
  }
  pass_acc_release(bars, accb, lane);
}

// ---- callbacks ----
// The pass's FP32 result as out[token * pitch + row] (a token's rows contiguous; pitch = kTile for
// a dense tile image).
struct EpiStoreF32 {
  float *out;
  int pitch = kTile;
  __device__ __forceinline__ void operator()(int row, int tok0, int n, const float (&v)[32]) const {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (i < n)
        out[size_t(tok0 + i) * size_t(pitch) + size_t(row)] = v[i];
  }
};

} // namespace unit
} // namespace attn
} // namespace m3ia
