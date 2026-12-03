#pragma once
// tcgen05 projection unit of the multi-request attention (PROJ and OPROJ share it): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, one pass of at most kCompactTokens = 64 tokens
// (every call of the instance); the MMA shape is M128 x N x K32
// (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with one UE8M0 scale per row
// and K32 block) with N = the pass's token count rounded up to 16 (mma_n), and column n of the
// result depends on token n alone.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// ia_unit_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch ([kblk 2][token 64][128 B] + [token
//       64][8 B], the B stage geometry below) from the image's K-block-major columns (codes
//       [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok rows each;
//       four stages at op scratch [0, 67,584).
// Tensor memory (columns of the CTA's 512-column allocation): the accumulator [0, 128) (lane =
// weight row, column = token), four SFA banks [256, 288) (8 columns per ring slot), four SFB banks
// [432, 464) (8 columns per B stage). A bank holds, for the page's two groups of four K32 blocks,
// the four-column scale layout of the MMA (column c of a group = the scale words of rows 32 c .. 32
// c + 31, the same words in every lane quarter; the MMA's scale-factor ids select the byte = the
// K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its SFA
// from lane quarter q, column q, and the SFB of token group g from lane quarter q, column g, so
// every quarter holds all four SFB columns and its own SFA column; the full copy in every quarter
// is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, all four warps: the A pages through the ring in page order (Producer::page, one
//     arrival per warp); ptid 32 also fills the B stages: all four stages after the gate, then
//     B_{j + 4} once page j + prefetched entered the ring (produce_pass);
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
#include <type_traits>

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
// The B stages' bytes (the unit layout's B stage region, ia_unit_layout.h): op scratch
// [kBStageOff, kBStageEnd).
constexpr uint32_t kBStageOff = unit_geom::kBStageOff;
constexpr uint32_t kBStageEnd = unit_geom::kBStageEnd;
static_assert(kBStageEnd <= kOpScratchBytes && kBStageOff % 1024 == 0 &&
                  unit_geom::kScratchEnd <= kOpScratchBytes,
              "the B stages at the start of the op scratch");
constexpr uint32_t kBRowBytes = unit_geom::kBRowBytes;
constexpr uint32_t kTmemAcc = unit_geom::kTmemAcc, kTmemSfa = unit_geom::kTmemSfa,
                   kTmemSfBank = unit_geom::kTmemSfBank;
static_assert(kTmemAcc + kNPass <= kTmemSfa &&
                  kTmemSfa + uint32_t(kRingSlots) * kTmemSfBank <= unit_geom::kTmemSfbC,
              "tensor memory: the accumulator, four SFA banks, then the SFB banks");
// The instruction descriptor of K32 step k with MMA N = n (a multiple of 16 up to kNPass; the
// result's columns are independent of N).
__host__ __device__ constexpr uint32_t idesc_kn(int k, int n) { return unit_geom::idesc_kn(k, n); }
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

// ---- barriers (12, static shared memory of the kernel; the B stages' barriers lie in the op
//   scratch, BGeo below) ----
struct Bars {
  uint64_t sfa[kRingSlots]; // count 4: consumer warps 0..3 (lane 0), the slot's SFA bank written
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs
  uint64_t acc_full[2];     // count 1: tcgen05.commit of the pass's MMAs
  uint64_t acc_free[2];     // count 8: lane 0 of every consumer warp after its epilogue loads
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 12, "unit mbarriers: sfa[4] mma[4] acc_full[2] acc_free[2]");
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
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
  __device__ __forceinline__ uint32_t sfa(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, sfa)) + 8u * i;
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
// Four B stages of at most kCompactTokens = 64 tokens (a pass of every call of the instance): stage
// s holds the codes [kblk 2][token 64][128 B] at the B stage base + 16 KiB s (K block q at + 8 KiB
// q, every K block 1 KiB aligned for the 128-B swizzle) and the scale rows [token 64][8 B] at + 64
// KiB + 512 s, the 67,584 bytes of the B stage region. Every B stage of a pass of up to four pages
// is issued at the gate, and the refill of stage j + 4 has three pages of MMAs to land under. The
// stages' mbarriers (the compact barriers bfull[4] bempty[4] sfb[4], 96 B at kCBarOff of the op
// scratch) are initialized for each unit phase (ia_tp7m_body.cuh compact_bar_init_one: before the
// producers' gate opens; invalidated before the bytes are repurposed), and their SFB banks are the
// tensor memory columns kTmemSfbC .. kTmemSfbC + 31. The MMAs of a pass take N = the pass width
// rounded up to 16 (the result columns are independent of N). The B stage counts (UnitBState /
// UnitCState::bitem) restart at 0 with the barriers in each unit phase.
constexpr int kCompactTokens = 64;
constexpr uint32_t kCStages = 4;
constexpr uint32_t kCKblkPitch = uint32_t(kCompactTokens) * 128u; // 8,192
constexpr uint32_t kCStagePitch = 2u * kCKblkPitch;               // 16,384
constexpr uint32_t kCSfOff = kCStages * kCStagePitch;             // 65,536
constexpr uint32_t kCSfPitch = uint32_t(kCompactTokens) * 8u;     // 512
constexpr uint32_t kTmemSfbC = unit_geom::kTmemSfbC;              // 432
constexpr uint32_t kCBarOff = unit_geom::kCBarOff; // 69,632 (op scratch, from the B stage base)
constexpr uint32_t kCBarBytes = 3u * kCStages * 8u;
static_assert(kBStageOff == 0 && kCSfOff + kCStages * kCSfPitch == kBStageEnd &&
                  kCKblkPitch % 1024u == 0 && kCStagePitch % 1024u == 0 && kCompactTokens <= kNPass,
              "the four stages fill the B stage region, every K block 1 KiB aligned");
static_assert(kTmemSfbC + kCStages * kTmemSfBank <= kTcTmemCols,
              "the compact SFB banks lie inside the allocation");
static_assert(kCBarOff >= kBStageEnd && kCBarOff % 8u == 0 &&
                  kCBarOff + kCBarBytes <= unit_geom::kStagingOff,
              "the compact stage barriers lie between the B stages and the staging window");
// The MMA N of a pass of ntok tokens (a multiple of 16, at least 16).
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 15) & ~15; }
// Stage st of the B stages at b (the B stage base): its codes, scale rows, SFB bank column and
// barriers.
struct BGeo {
  static constexpr uint32_t kStages = kCStages, kShift = 2u, kKblkPitch = kCKblkPitch;
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kCStagePitch;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return b + kCSfOff + st * kCSfPitch;
  }
  __device__ static __forceinline__ uint32_t sfb_col(uint32_t st) {
    return kTmemSfbC + st * kTmemSfBank;
  }
  // count 1 + tx: ptid 32's arrive.expect_tx, completed by the stage's three copies
  __device__ static __forceinline__ uint32_t bfull(uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * st;
  }
  // count 1: the retire lane, once the MMAs of the stage's page retired
  __device__ static __forceinline__ uint32_t bempty(uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (kCStages + st);
  }
  // count 4: lane 0 of consumer warps 0..3, the stage's SFB bank is written
  __device__ static __forceinline__ uint32_t sfb(uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (2u * kCStages + st);
  }
};
// K32 step k of a B stage's K blocks.
__device__ __forceinline__ uint32_t kstep_off_b(int k) {
  return uint32_t(k >> 2) * BGeo::kKblkPitch + uint32_t(k & 3) * 32u;
}

// ---- the token image of a pass ----
struct BImage {
  const uint8_t *codes; // [kblk][ncap][128 B], 16-B chunk c of token t at chunk c ^ (t & 7)
  const uint8_t *sf;    // [page][ncap][8 B]
  int ncap;             // token capacity of the image (row pitch of a K block)
  int kpage0;           // image page of the unit's first page
  int tok0, ntok; // the pass's tokens: tok0 a multiple of 8 (the swizzle phase of the stage rows =
                  // the image's), ntok a multiple of 8, <= kCompactTokens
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
// Producer warp 9 as a whole (ptid 32 .. 63): the B stage of page j of the pass (the stage is free
// once the retire warp released its previous page): every lane waits the stage's bempty (no
// single-lane wait in a divergent branch), the issuer (ptid 32) arms the stage's full barrier and
// issues its bulk copies. The issuer has made the image rows visible to the async proxy
// (operand_fence after its acquire of the image's counter).
__device__ __forceinline__ void issue_b(uint32_t bstage_s, UnitBState &bs, const BImage &img, int j,
                                        bool issuer) {
  using G = BGeo;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), use = bs.bitem >> G::kShift;
  mbar_wait(G::bempty(bstage_s, stage), (use & 1u) ^ 1u);
  ++bs.bitem;
  if (!issuer)
    return;
  const uint32_t full = G::bfull(bstage_s, stage), dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  mbar_arrive_expect_tx(full, rows * kBRowBytes);
  const int page = img.kpage0 + j;
#pragma unroll
  for (int q = 0; q < 2; ++q)
    bulk_g2s(dst + uint32_t(q) * G::kKblkPitch,
             img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
             rows * 128u, full);
  bulk_g2s(G::sf(bstage_s, stage),
           img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u, full);
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// All four producer warps, one pass: pages `prefetched` .. npages - 1 of the unit through the ring,
// ptid 32 filling the B stages: the first four (one per stage, at most npages) at once after gate()
// (the image's readiness and operand_fence), then B_{j + 4} right after page j + prefetched entered
// the ring (both wait for the MMAs of page j: the slot of page j + prefetched is freed by them when
// prefetched = kRingSlots, the stage of page j + 4, the previous use of that stage, by them always;
// a B fill never precedes the arrival on a page the MMAs it waits for depend on, so there is no
// cycle for any prefetched >= 0). Pages 0 .. prefetched - 1 were issued by the caller (produce_a)
// ahead of the pass; prefetched >= 2 keeps the scale feed of page j + prefetched from waiting for
// the retirement of page j. prefetched <= npages: the consumers take exactly npages ring items per
// pass, so a caller that issued more pages than the unit has (a 2-page unit after a 4-page
// prefetch) desynchronizes the ring and hangs. Every producer thread waits on each page's empty
// barrier by parity (Producer::page) while only the four warps' lane 0 arrive on the full barriers,
// so a thread that falls two ring phases behind would wait for a phase that may never come: no
// thread of the pass may be delayed alone. Callers delay whole warps only: the holds of
// ia_tp7m_proj.cuh phase_proj (a single-unit CTA without a NORM task) and ia_tp7m_oproj.cuh
// produce_unit (an item-free CTA's K-half-0 unit) make producer warps 8, 10 and 11 wait, before the
// pass, for the ring full phase of a page their own lanes 0 arrived on (warp 9 enters the pass at
// once); every page's full barrier counts all four warps' lane-0 arrivals, so no warp can run two
// ring phases ahead of a held one.
template <class Gate>
__device__ __forceinline__ void produce_pass(Producer &prod, UnitBState &bs, uint32_t bstage_s,
                                             const uint8_t *pages, int npages, int prefetched,
                                             const BImage &img, Gate &&gate) {
  constexpr int kAhead = int(BGeo::kStages); // B stages issued at the gate
  // warp 9 (ptid 32 .. 63) as a whole: the gate's poll and every B stage's bempty wait on all its
  // lanes (no single-lane wait loop in a divergent branch); ptid 32 issues the B stages' copies
  const bool b_lane = prod.ptid == 32, b_warp = (prod.ptid >> 5) == 1;
  if (b_warp) {
    gate();
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      if (i < npages)
        issue_b(bstage_s, bs, img, i, b_lane);
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (j + prefetched < npages)
      prod.page(pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    if (b_warp && j + kAhead < npages)
      issue_b(bstage_s, bs, img, j + kAhead, b_lane);
  }
  if (!b_warp)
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
// The eight MMAs of one page with the operands the caller formed before its waits: the step-0
// descriptors da, db of the ring slot's page and of the B stage, the scale banks sfa / sfb; first =
// the pass's first page (its first MMA overwrites the accumulator). Each K32 step at its constant
// byte offset from the step-0 descriptor: the page and the B stage are 1,024-B aligned shared
// addresses below 256 KiB and the offsets multiples of 16, so the 14-bit start field never carries
// and da + off / 16 == desc_sw128(page_s + off).
__device__ __forceinline__ void issue_page_pre(uint32_t tmem, uint64_t da, uint64_t db,
                                               uint32_t sfa, uint32_t sfb, bool first, int nmma) {
  const uint32_t acc = tmem + kTmemAcc;
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    mma_mx(acc, da + uint64_t(kstep_off(k) >> 4), db + uint64_t(kstep_off_b(k) >> 4),
           idesc_kn(k, nmma), sfa + 4u * uint32_t(k >> 2), sfb + 4u * uint32_t(k >> 2),
           uint32_t(!first || k > 0));
}
// All 256 consumer threads: the main loop of one pass of a unit of npages pages (scale feed, MMAs,
// retire), then the wait for the pass's accumulator; the state is advanced to the pass end (the
// caller runs the epilogue and arrives acc_free). Returns the accumulator barrier index of the
// pass. The scale-feed warps wait with tc_bar_wait (try_wait re-polled at once, no sleep), the
// retire warp with mbar_wait: the slot cycle latency, copy -> scales -> MMAs -> retire -> refill,
// bounds the page rate, so the lanes on that chain do not sleep. One lane of the (fully active)
// warp, elect.sync: true on exactly one lane (the lowest active one).
__device__ __forceinline__ bool unit_elect_one() {
  uint32_t e;
  asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(e));
  return e != 0u;
}
// A consumer thread's work for the end of the pass, run before its accumulator wait
// (pass_mainloop's late hook).
struct NoLate {
  __device__ __forceinline__ void operator()() const {}
};
template <class Late = NoLate>
__device__ __forceinline__ uint32_t pass_mainloop(Consumer &cons, UnitCState &cs,
                                                  const BarAddrs &bars, uint32_t bstage_s,
                                                  uint32_t tmem, int npages, int lane, int warp,
                                                  int nmma, Late *late = nullptr) {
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
      // the waits of conditions that usually hold already first (the bank releases of the slot's
      // and the stage's earlier pages, the B stage, issued pages ahead), the page itself (from HBM,
      // usually the last to complete) last, so the scale feed follows the page's arrival without
      // further waits; the same four waits, in another order
      tc_bar_wait(bars.mma(slot), par ^ 1u); // the slot's previous page retired its bank
      tc_bar_wait(G::bempty(bstage_s, stage), (use & 1u) ^ 1u);    // the stage's bank retired
      tc_bar_wait(G::bfull(bstage_s, stage), use & 1u);            // the B stage landed
      tc_bar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u); // the page landed
      tc_fence_after();
      const uint32_t sa = cons.ring.ring_s + slot * kRingSlotBytes + kPageSfOff;
      const uint32_t sb = G::sf(bstage_s, stage);
      uint32_t va[8], vb[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 xa = lds_64(sa + uint32_t(32 * c + lane) * 8u);
        // a stage holds the scales of 64 tokens (MMA N <= 64): the columns of tokens 64.. are
        // not read
        const uint2 xb = c >= 2 ? make_uint2(0u, 0u) : lds_64(sb + uint32_t(32 * c + lane) * 8u);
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
        mbar_arrive(G::sfb(bstage_s, stage));
      }
      ph ^= 1u << slot;
    }
  } else if (warp == 4) {
    // the MMAs: the whole warp walks the pages (its waits and the warp-uniform operand addresses),
    // one elected lane issues and commits (elect.sync of the full warp: always the same lane, so
    // every commit tracks all of that lane's MMAs, as with one fixed issuing lane); the operands
    // stay in uniform registers. One accumulator: pass p overwrites it, so its first MMA waits
    // until every consumer warp read pass p - 1 out (acc_free of pass p - 1: barrier (p - 1) & 1,
    // its completion number (p - 1) >> 1); a wait for pass p - 2's release alone would let a slow
    // warp's last epilogue load race the next pass's first MMA.
    if (pass > 0u)
      mbar_wait(bars.acc_free((pass - 1u) & 1u), ((pass - 1u) >> 1) & 1u);
    tc_fence_after();
    // the ring and B-stage shared bases once per thread, through opaque moves: ptxas otherwise
    // re-materializes the shared window base (S2UR SR_CgaCtaId, shift, add) in every page's elected
    // issue branch, ahead of the page's MMA descriptors (the item loops do the same)
    uint32_t ring_s0, bstage_s0;
    asm("mov.b32 %0, %1;" : "=r"(ring_s0) : "r"(cons.ring.ring_s));
    asm("mov.b32 %0, %1;" : "=r"(bstage_s0) : "r"(bstage_s));
#pragma unroll 1
    for (int j = 0; j < npages; ++j) {
      const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
      const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & (G::kStages - 1u),
                     use = bitem >> G::kShift;
      // the page's descriptors and scale banks formed before its waits and pinned by an empty
      // volatile asm (the operands of issue_page_pre)
      uint64_t pda = desc_sw128(ring_s0 + slot * kRingSlotBytes),
               pdb = desc_sw128(G::codes(bstage_s0, stage));
      uint32_t psfa = tmem + kTmemSfa + slot * kTmemSfBank, psfb = tmem + G::sfb_col(stage);
      asm volatile("" : "+l"(pda), "+l"(pdb), "+r"(psfa), "+r"(psfb));
      // the page and the B stage first (this thread observes the bulk copies' barriers itself; the
      // scale feed waited both before its arrivals), then the scale feed's sfa arrivals, the last
      // to complete. sfa covers both scale banks: each scale-feed warp makes its sfa arrival after
      // both tcgen05.st (SFA and SFB bank), its tcgen05.wait::st and fence::before_thread_sync, so
      // the stage's sfb phase (arrived right after sfa by the same lanes) needs no wait here
      mbar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
      mbar_wait(G::bfull(bstage_s, stage), use & 1u);
      mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
      tc_fence_after();
      if (unit_elect_one()) {
        issue_page_pre(tmem, pda, pdb, psfa, psfb, j == 0, nmma);
        tc_commit(bars.mma(slot));
      }
      __syncwarp();
      ph ^= 1u << slot;
    }
    if (unit_elect_one())
      tc_commit(bars.acc_full(accb));
    __syncwarp();
  } else if (warp == 5) {
    // retire: the ring slot and the B stage of each page once its MMAs completed. The whole warp
    // walks the pages and waits each page's MMAs (every lane: no single-lane wait loop in a
    // divergent branch); lane 0 makes the arrivals
#pragma unroll 1
    for (int j = 0; j < npages; ++j) {
      const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
      const uint32_t stage = (bitem0 + uint32_t(j)) & (G::kStages - 1u);
      mbar_wait(bars.mma(slot), (ph >> slot) & 1u);
      if (lane == 0) {
        mbar_arrive_count(cons.ring.empty_s + slot * 8u, uint32_t(kConsumerThreads));
        mbar_arrive(G::bempty(bstage_s, stage));
      }
      ph ^= 1u << slot;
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
  if constexpr (!std::is_same<Late, NoLate>::value) {
    // the late hook: warps 0..5 reach this point at the end of their pass roles; warps 6 and 7 (no
    // role) first wait for the MMAs of page npages - 2 (that page's mma phase of its slot: no later
    // page of the pass uses the slot, and the next pass needs this thread, so the phase is the
    // slot's current or previous one)
    if (warp >= 6 && npages >= 2) {
      uint32_t ph2 = cs.ph;
#pragma unroll 1
      for (int jj = 0; jj < npages - 2; ++jj)
        ph2 ^= 1u << ((item0 + uint32_t(jj)) & (kRingSlots - 1));
      const uint32_t sl = (item0 + uint32_t(npages - 2)) & (kRingSlots - 1);
      tc_bar_wait(bars.mma(sl), (ph2 >> sl) & 1u);
    }
    (*late)();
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
// (warp w: rows 32 (w & 3) + lane, the chunk of tokens 32 (w >> 2) .. of the pass of at most 64
// tokens; both warp halves work). cons.item and the state advance by the pass.
template <class Epi>
__device__ __forceinline__ void consume_pass(Consumer &cons, UnitCState &cs, const BarAddrs &bars,
                                             uint32_t bstage_s, uint32_t tmem, int npages, int ntok,
                                             Epi &&epi, int lane, int warp) {
  const uint32_t accb =
      pass_mainloop(cons, cs, bars, bstage_s, tmem, npages, lane, warp, mma_n(ntok));
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + kTmemAcc;
  const int row = 32 * (warp & 3) + lane;
  const int tok0 = 32 * (warp >> 2);
  if (tok0 < ntok) { // warp-uniform
    float v[32];
    tmem_ld_x32(acc_s + uint32_t(tok0), v);
    tc_ld_wait();
    epi(row, tok0, min(32, ntok - tok0), v);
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
  // value pairs rounded by one cvt.rn.bf16x2.f32 (each half the RN bf16 of its value:
  // f32_to_bf16_bits' bits); all 32 tokens are stored, with no test against ntok (the stores stay
  // inside the group's 64 token rows; rec reads tokens < ntok only)
  (void)ntok;
#pragma unroll
  for (int i = 0; i < 32; i += 2) {
    const uint32_t w = pack_bf16x2(v[i], v[i + 1]);
    asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                 "h"(uint16_t(w & 0xffffu))
                 : "memory");
    asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i + 1) * (uint32_t(kTile) * 2u)),
                 "h"(uint16_t(w >> 16))
                 : "memory");
  }
}
// The same pass with the staged epilogue: warp w loads the chunk of tokens 64 g + 32 (w >> 2) ..
// for its lane quarter's rows, pre(row, tok0, n, v) may change the FP32 values in place (the OPROJ
// K half 0 adds the K half 1 partial), the values are stored rounded, a consumer barrier, rec, a
// second barrier frees the staging.
template <class Pre, class Rec, class Late = NoLate>
__device__ __forceinline__ void
consume_pass_staged_pre(Consumer &cons, UnitCState &cs, const BarAddrs &bars, uint32_t bstage_s,
                        uint32_t tmem, int npages, int ntok, uint32_t staging_s, Pre &&pre,
                        Rec &&rec, int tid, int lane, int warp, Late *late = nullptr) {
  const uint32_t accb =
      pass_mainloop<Late>(cons, cs, bars, bstage_s, tmem, npages, lane, warp, mma_n(ntok), late);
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
