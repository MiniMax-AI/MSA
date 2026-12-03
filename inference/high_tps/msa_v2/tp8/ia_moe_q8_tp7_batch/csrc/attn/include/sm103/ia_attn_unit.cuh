#pragma once
// tcgen05 projection unit of the multi-request attention (PROJ and OPROJ share it): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, taken 128 at a time (a pass); the MMA shape is
// fixed at M128 x N128 x K32 (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with
// one UE8M0 scale per row and K32 block), so the instruction stream is the same for every token
// count: only the bulk-copy sizes of the token operand and the epilogue range follow N, and column
// n of the result depends on token n alone.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// ia_unit_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch with the same geometry
//       ([kblk 2][token 128][128 B] + [token 128][8 B]) from the image's K-block-major columns
//       (codes [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok
//       rows each; two stages at op scratch [0, 67,584).
// Tensor memory (columns of the CTA's 512-column allocation): the accumulator [0, 128) (lane =
// weight row, column = token), four SFA banks [256, 288) (8 columns per ring slot), two SFB banks
// [288, 304) (8 columns per B stage). A bank holds, for the page's two groups of four K32 blocks,
// the four-column scale layout of the MMA (column c of a group = the scale words of rows 32 c .. 32
// c + 31, the same words in every lane quarter; the MMA's scale-factor ids select the byte = the
// K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its SFA
// from lane quarter q, column q, and the SFB of token group g from lane quarter q, column g, so
// every quarter holds all four SFB columns and its own SFA column; the full copy in every quarter
// is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, all four warps: the A pages through the ring in page order (Producer::page, one
//     arrival per warp); ptid 32 also fills the B stages: both stages after the gate, then
//     B_{j + 2} once page j + prefetched entered the ring (produce_pass);
//   consumer warps 0..3: the scale factors of each page into the banks as the page and its B
//     stage land, at most the ring depth ahead of the MMAs (a bank is rewritten only after the
//     MMAs of its previous page retired);
//   consumer warp 4 lane 0: the MMAs (eight per page) and the commits (mma[slot] per page,
//     acc_full at the pass end);
//   consumer warp 5 lane 0: retires each page once mma[slot] completed (ring empty, B stage
//     empty);
//   all eight consumer warps: the epilogue of the pass (tcgen05.ld of 32-token column chunks into
//     registers, the caller's callback per (row, chunk)), then acc_free.
// A warp that executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads) never
// holds a single-thread loop at the same time: the issue and retire lanes run their loops to the
// end before their warps rejoin for the epilogue.
//
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot: the ring also carries pages that are not unit pages), the accumulator
// barriers from the pass count.
//
// Epilogues: consume_pass (register callback) and consume_pass_staged_pre (an FP32 pre-rounding
// callback, bf16 staging and a record callback: the OPROJ K half 0).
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
__host__ __device__ constexpr uint32_t idesc_k(int k) { return unit_geom::idesc_k(k); }
// K-major 128-byte-swizzle shared memory descriptor: start address, LBO unused (1), SBO = 8 rows x
// 128 B, version 1, layout 2 (128-B swizzle). The K32 step k of a page starts at + (k >> 2) x
// kKblkBytes + (k & 3) x 32 B.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024u >> 4) << 32) |
         (uint64_t(1) << 46) | (uint64_t(2) << 61);
}
__device__ __forceinline__ uint32_t kstep_off(int k) {
  return uint32_t(k >> 2) * kKblkBytes + uint32_t(k & 3) * 32u;
}

// ---- barriers (18, static shared memory of the kernel) ----
struct Bars {
  uint64_t bfull[kBStages];  // count 1 + tx: ptid 32's arrive.expect_tx, completed by the stage's
                             // three copies
  uint64_t bempty[kBStages]; // count 1: the retire lane, once the MMAs of the stage's page retired
  uint64_t
      sfa[kRingSlots];    // count 4: lane 0 of consumer warps 0..3, the slot's SFA bank is written
  uint64_t sfb[kBStages]; // count 4: the same warps, the stage's SFB bank is written
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs
  uint64_t acc_full[2];     // count 1: tcgen05.commit of the pass's MMAs
  uint64_t acc_free[2];     // count 8: lane 0 of every consumer warp after its epilogue loads
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 18,
              "unit mbarriers: bfull[2] bempty[2] sfa[4] sfb[2] mma[4] acc_full[2] acc_free[2]");
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
#pragma unroll
  for (int i = 0; i < kBStages; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, bfull)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, bempty)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, sfb)) + 8u * i, 4u);
  }
#pragma unroll
  for (int i = 0; i < kRingSlots; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, sfa)) + 8u * i, 4u);
    mbar_init(s + uint32_t(offsetof(Bars, mma)) + 8u * i, 1u);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, acc_full)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, acc_free)) + 8u * i, uint32_t(kConsumerWarps));
  }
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

// ---- B stage geometry: stage st at the B stage base + st x kBStageBytes (codes, then the scale
//   rows at + kPageSfOff), its SFB bank at tensor memory column kTmemSfb + st x kTmemSfBank ----
struct BGeo {
  static constexpr uint32_t kStages = uint32_t(kBStages), kShift = 1u;
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes + kPageSfOff;
  }
  __device__ static __forceinline__ uint32_t sfb_col(uint32_t st) {
    return kTmemSfb + st * kTmemSfBank;
  }
};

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
// One thread (ptid 32): the B stage of page j of the pass (the stage is free once the retire lane
// released its previous page). The caller has made the image rows visible to the async proxy
// (operand_fence after its acquire of the image's counter).
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j) {
  using G = BGeo;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), use = bs.bitem >> G::kShift;
  mbar_wait(bars.bempty(stage), (use & 1u) ^ 1u);
  const uint32_t full = bars.bfull(stage), dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  mbar_arrive_expect_tx(full, rows * kBRowBytes);
  const int page = img.kpage0 + j;
#pragma unroll
  for (int q = 0; q < 2; ++q)
    bulk_g2s(dst + uint32_t(q) * kKblkBytes,
             img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
             rows * 128u, full);
  bulk_g2s(G::sf(bstage_s, stage),
           img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u, full);
  ++bs.bitem;
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// All four producer warps, one pass: pages `prefetched` .. npages - 1 of the unit through the ring,
// ptid 32 filling the B stages: both stages at once after gate() (the image's readiness and
// operand_fence), then B_{j + 2} right after page j + prefetched entered the ring (both wait for
// the MMAs of page j: the slot of page j + prefetched is freed by them when prefetched =
// kRingSlots, the B stage of page j + 2 by them always; a B fill never precedes the arrival on a
// page the MMAs it waits for depend on, so there is no cycle for any prefetched >= 0). Pages 0 ..
// prefetched - 1 were issued by the caller (produce_a) ahead of the pass; prefetched >= 2 keeps the
// scale feed of page j + prefetched from waiting for the retirement of page j. prefetched <=
// npages: the consumers take exactly npages ring items per pass, so a caller that issued more pages
// than the unit has (a 2-page unit after a 4-page prefetch) desynchronizes the ring and hangs.
template <class Gate>
__device__ __forceinline__ void produce_pass(Producer &prod, UnitBState &bs, const BarAddrs &bars,
                                             uint32_t bstage_s, const uint8_t *pages, int npages,
                                             int prefetched, const BImage &img, Gate &&gate) {
  constexpr int kAhead = int(BGeo::kStages); // B stages issued at the gate
  const bool b_lane = prod.ptid == 32;
  if (b_lane) {
    gate();
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      if (i < npages)
        issue_b(bars, bstage_s, bs, img, i);
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (j + prefetched < npages)
      prod.page(pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    if (b_lane && j + kAhead < npages)
      issue_b(bars, bstage_s, bs, img, j + kAhead);
  }
  if (!b_lane)
    bs.bitem += uint32_t(npages);
}

// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
  uint32_t pass; // passes on the accumulator barriers (pass_mainloop) completed so far by this CTA:
                 // the parity of acc_full / acc_free
  uint32_t ph; // bit s: parity of the next mma / sfa phase of ring slot s (unit pages the slot has
               // held, mod 2)
};
__device__ __forceinline__ void mma_mx(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                       uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}" ::
          "r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
      : "memory");
}
// The eight MMAs of one page: ring slot page_s, B stage stage_s, banks sfa / sfb; first = the
// pass's first page (its first MMA overwrites the accumulator).
__device__ __forceinline__ void issue_page(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                           uint32_t sfa, uint32_t sfb, bool first) {
  const uint32_t acc = tmem + kTmemAcc;
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    mma_mx(acc, desc_sw128(page_s + kstep_off(k)), desc_sw128(stage_s + kstep_off(k)), idesc_k(k),
           sfa + 4u * uint32_t(k >> 2), sfb + 4u * uint32_t(k >> 2), uint32_t(!first || k > 0));
}
// All 256 consumer threads: the main loop of one pass of a unit of npages pages (scale feed, MMAs,
// retire), then the wait for the pass's accumulator; the state is advanced to the pass end (the
// caller runs the epilogue and arrives acc_free). Returns the accumulator barrier index of the
// pass. The scale-feed warps poll with the back-off (tc_bar_wait); the retire lane spins: the slot
// cycle (copy -> scales -> MMAs -> retire -> refill) bounds the page rate.
__device__ __forceinline__ uint32_t pass_mainloop(Consumer &cons, UnitCState &cs,
                                                  const BarAddrs &bars, uint32_t bstage_s,
                                                  uint32_t tmem, int npages, int lane, int warp) {
  using G = BGeo;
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
      // the page landed, the slot's previous page retired its bank, the B stage landed, the
      // stage's previous page retired its bank
      tc_bar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
      tc_bar_wait(bars.mma(slot), par ^ 1u);
      tc_bar_wait(bars.bfull(stage), use & 1u);
      tc_bar_wait(bars.bempty(stage), (use & 1u) ^ 1u);
      tc_fence_after();
      const uint32_t sa = cons.ring.ring_s + slot * kRingSlotBytes + kPageSfOff;
      const uint32_t sb = G::sf(bstage_s, stage);
      uint32_t va[8], vb[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 xa = lds_64(sa + uint32_t(32 * c + lane) * 8u);
        const uint2 xb = lds_64(sb + uint32_t(32 * c + lane) * 8u);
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
        mbar_arrive(bars.sfa(slot));
        mbar_arrive(bars.sfb(stage));
      }
      ph ^= 1u << slot;
    }
  } else if (warp == 4) {
    if (lane == 0) {
      // The MMAs. One accumulator: pass p overwrites it, so its first MMA waits until every
      // consumer warp read pass p - 1 out (acc_free of pass p - 1: barrier (p - 1) & 1, its
      // completion number (p - 1) >> 1); a wait for an earlier pass's release would let a warp's
      // last epilogue load of pass p - 1 race the first MMA of pass p.
      if (pass > 0u)
        mbar_wait(bars.acc_free((pass - 1u) & 1u), ((pass - 1u) >> 1) & 1u);
      tc_fence_after();
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & (G::kStages - 1u),
                       use = bitem >> G::kShift;
        mbar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
        mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
        mbar_wait(bars.bfull(stage), use & 1u);
        mbar_wait(bars.sfb(stage), use & 1u);
        tc_fence_after();
        issue_page(tmem, cons.ring.ring_s + slot * kRingSlotBytes, G::codes(bstage_s, stage),
                   tmem + kTmemSfa + slot * kTmemSfBank, tmem + G::sfb_col(stage), j == 0);
        tc_commit(bars.mma(slot));
        ph ^= 1u << slot;
      }
      tc_commit(bars.acc_full(accb));
    }
    __syncwarp();
  } else if (warp == 5) {
    if (lane == 0) {
      // retire: the ring slot and the B stage of each page once its MMAs completed
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        const uint32_t stage = (bitem0 + uint32_t(j)) & (G::kStages - 1u);
        mbar_wait(bars.mma(slot), (ph >> slot) & 1u);
        mbar_arrive_count(cons.ring.empty_s + slot * 8u, uint32_t(kConsumerThreads));
        mbar_arrive(bars.bempty(stage));
        ph ^= 1u << slot;
      }
    }
    __syncwarp();
  }
  // every warp: the same final slot parities (the three loops flip the same bits)
  if (warp >= 4) {
    ph = cs.ph;
#pragma unroll 1
    for (int j = 0; j < npages; ++j)
      ph ^= 1u << ((item0 + uint32_t(j)) & (kRingSlots - 1));
  }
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
// advance by the pass.
template <class Epi>
__device__ __forceinline__ void consume_pass(Consumer &cons, UnitCState &cs, const BarAddrs &bars,
                                             uint32_t bstage_s, uint32_t tmem, int npages, int ntok,
                                             Epi &&epi, int lane, int warp) {
  const uint32_t accb = pass_mainloop(cons, cs, bars, bstage_s, tmem, npages, lane, warp);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + kTmemAcc;
  const int row = 32 * (warp & 3) + lane;
#pragma unroll 1
  for (int c = 0; c < 2; ++c) {
    const int tok0 = 64 * (warp >> 2) + 32 * c;
    if (tok0 < ntok) { // warp-uniform
      float v[32];
      tmem_ld_x32(acc_s + uint32_t(tok0), v);
      tc_ld_wait();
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
// The same pass with the staged epilogue: warp w loads the chunk of tokens 64 g + 32 (w >> 2) ..
// for its lane quarter's rows, pre(row, tok0, n, v) may change the FP32 values in place (the OPROJ
// K half 0 adds the K half 1 partial), the values are stored rounded, a consumer barrier, rec, a
// second barrier frees the staging.
template <class Pre, class Rec>
__device__ __forceinline__ void
consume_pass_staged_pre(Consumer &cons, UnitCState &cs, const BarAddrs &bars, uint32_t bstage_s,
                        uint32_t tmem, int npages, int ntok, uint32_t staging_s, Pre &&pre,
                        Rec &&rec, int tid, int lane, int warp) {
  const uint32_t accb = pass_mainloop(cons, cs, bars, bstage_s, tmem, npages, lane, warp);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + kTmemAcc;
  const int row = 32 * (warp & 3) + lane;
#pragma unroll 1
  for (int g = 0; g * int(kStageGroup) < ntok; ++g) {
    const int tok0 = g * int(kStageGroup) + 32 * (warp >> 2);
    if (tok0 < ntok) { // warp-uniform
      float v[32];
      tmem_ld_x32(acc_s + uint32_t(tok0), v);
      tc_ld_wait();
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
// Adds an FP32 partial written by another CTA in this launch (read at L2, after the caller's
// acquire of its counter): v[i] = v[i] + part[(tok0 + i) * pitch + row] with round-to-nearest, part
// = the slice base of the unit's tile and pass.
struct PreAddF32 {
  const float *part;
  int pitch;
  __device__ __forceinline__ void operator()(int row, int tok0, int n, float (&v)[32]) const {
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (i < n)
        v[i] = __fadd_rn(v[i], __ldcg(part + size_t(tok0 + i) * size_t(pitch) + size_t(row)));
  }
};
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
