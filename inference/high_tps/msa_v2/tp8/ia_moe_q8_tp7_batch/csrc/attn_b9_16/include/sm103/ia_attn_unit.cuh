#pragma once
// tcgen05 projection unit of the multi-request attention (PROJ and OPROJ share it): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, taken 128 at a time (a pass); the MMA shape is
// M128 x N x K32 (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with one UE8M0
// scale per row and K32 block), N = the pass's tokens rounded up to 8 (mma_n; every PROJ / OPROJ
// pass): the bulk-copy sizes of the token operand, the MMA N and the epilogue range follow the
// pass's token count, and column n of the result depends on token n alone.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// ia_unit_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch with the same geometry ([kblk 2][token
//       128][128 B] + [token 128][8 B]) from the image's K-block-major columns (codes
//       [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok rows each
//       (scales on bsf, K block 0 on bfull, K block 1 on bfull1: the MMA lane issues a page's first
//       four MMAs once K block 0 landed); two stages at op scratch [0, 67,584).
// Tensor memory (columns of the CTA's 512-column allocation): two accumulators [0, 128) and
// [128, 256), pass p in acc_col(p & 1) (lane = weight row, column = token), four SFA banks
// [256, 288) (8 columns per ring slot), four SFB banks [288, 320) (8 columns each, by B item,
// sfb_bank_col), and the second chain's accumulator kTmemAccX [384, 512) (OPROJ kh = 0 units). A
// bank holds, for the page's two groups of four K32 blocks, the four-column scale layout of the MMA
// (column c of a group = the scale words of rows 32 c .. 32 c + 31, the same words in every lane
// quarter; the MMA's scale-factor ids select the byte = the K32 block inside the group). The MMA's
// sub-partition q (rows 32 q .. 32 q + 31) reads its SFA from lane quarter q, column q, and the SFB
// of token group g from lane quarter q, column g, so every quarter holds all four SFB columns and
// its own SFA column; the full copy in every quarter is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, all four warps: the A pages through the ring in page order (Producer::page, one
//     arrival per warp, the copy issued by producer warp 1; the in-pass refills with the ring full
//     of the pass's pages: Producer::page_refill, ptid 32 (CTA thread 288) issues the copy and
//     makes the full barrier's arrivals once producer warp 1 observed the sfa and mma phases of the
//     slot's previous page); producer warp 0 (converged, one elected lane issues) also fills the B
//     stages: both stages after the gate, then B_{j + 2} ahead of the A page j + prefetched
//     (produce_pass; in-pass refills once page j's sfa and mma phases completed, observed by warp 0
//     itself: the on-commit path, the general path with prefetched >= 1, which refills the scale
//     rows and K block 0 already after page j's sfa and mma_lo phases; with prefetched = 0 and for
//     a pass's first two stages, after the stage's bempty);
//   consumer warps 0..3: the scale factors of each page into the banks as the page and its B stage
//     land, at most the ring depth ahead of the MMAs (a bank is rewritten only after the MMAs of
//     its previous page retired); each warp's sfa arrival follows its reads of the page's and the
//     stage's scale rows (the release of those generic reads, acquired by every refill of the slot
//     or stage, directly or through the retire lane); its sfb arrival has no waiter in
//     pass_mainloop;
//   before a page each warp waits for the retire lane's ring empty arrival of the slot's previous
//     page (item - 4: back-pressure on the retire lane's sfa parity wait);
//   consumer warp 7 (converged, one elected lane issues; two alternating accumulators): the MMAs
//     (eight per page: two asm blocks of four, K block 0's after bfull and K block 1's after
//     bfull1) and the commits (mma_lo[stage] after a page's first four MMAs, mma[slot] per page,
//     acc_full at the pass end); consumer warp 5 lane 0: retires each page once its sfa and
//     mma[slot] phases completed (ring empty, B stage empty); all eight consumer warps: the
//     epilogue of the pass (tcgen05.ld of 32-token column chunks into registers, the caller's
//     callback per (row, chunk)) and acc_free (consume_pass: once its loads completed, before its
//     callbacks; the OPROJ kh = 0 unit's staged epilogue: after its groups).
//   A warp that executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads)
//     never holds a single-thread loop at the same time: the issue and retire lanes run their loops
//     to the end before their warps rejoin for the epilogue.
//
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot; every ring item of this kernel is a unit page, so it equals (item >> 2) & 1,
// the parity of produce_pass's in-pass refill waits), the accumulator barriers from the pass count.
//
// Epilogue: consume_pass (register callback), run by the layer kernel's PROJ units and OPROJ
// kh = 1 units; its OPROJ kh = 0 units run consume_kh0 (ia_tp7m_oproj.cuh: pass_mainloop and its
// own staged epilogue, with stage_bf16_chunk below).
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
static_assert(kTmemAcc + 2 * kNPass <= kTmemSfa &&
                  kTmemSfa + uint32_t(kRingSlots) * kTmemSfBank == kTmemSfb &&
                  kTmemSfb + uint32_t(kBStages) * kTmemSfBank == unit_geom::kTmemEnd &&
                  unit_geom::kTmemEnd <= kTcTmemCols,
              "tensor memory: accumulator, four SFA banks, two SFB banks");
// The instruction descriptor of K32 step k for MMA N = n (a multiple of 8 up to kNPass; the
// result's columns are independent of N).
__host__ __device__ constexpr uint32_t idesc_kn(int k, int n) { return unit_geom::idesc_kn(k, n); }

// ---- barriers (24, static shared memory of the kernel) ----
struct Bars {
  uint64_t bfull[kBStages];  // count 1 + tx: the arrive.expect_tx of producer warp 0's elected
                             // lane, completed by the stage's K block 0 copy
  uint64_t bempty[kBStages]; // count 1: the retire lane, after the sfa (scale-row reads) and mma
                             // phases of the stage's page
  uint64_t sfa[kRingSlots];  // count 4: lane 0 of consumer warps 0..3, after the warp read the
                             // page's and the stage's scale rows and stored both banks
                             // (tcgen05.wait::st): the release every refill of the slot or stage
                             // acquires (directly or through the retire lane)
  uint64_t sfb[kBStages];    // count 4: the same warps, the stage's SFB bank is written
  uint64_t mma[kRingSlots];  // count 1: tcgen05.commit of the page's eight MMAs
  uint64_t acc_full[2];      // count 1: tcgen05.commit of the pass's MMAs
  uint64_t acc_free[2];      // count 8: lane 0 of every consumer warp after its epilogue loads
  uint64_t bsf[kBStages];    // count 1 + tx: producer warp 0's elected lane's arrive.expect_tx,
                             // completed by the stage's scale copy (issued ahead of its two code
                             // copies, so the scale feed runs while the codes land)
  uint64_t bfull1[kBStages]; // count 1 + tx: the stage's K block 1 copy (bfull: its K block 0
                             // copy), so a page's first four MMAs need only the first K block
  uint64_t mma_lo[kBStages]; // count 1: tcgen05.commit after the first four MMAs (K block 0) of
                             // each page of the stage (pass_mainloop), so the in-pass refill of the
                             // stage's scale rows and K block 0 need not wait for the page's last
                             // four MMAs (produce_pass)
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 24, "unit mbarriers: bfull[2] bempty[2] sfa[4] sfb[2] mma[4] "
                               "acc_full[2] acc_free[2] bsf[2] bfull1[2] mma_lo[2]");
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
#pragma unroll
  for (int i = 0; i < kBStages; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, bfull)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, bempty)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, sfb)) + 8u * i, 4u);
    mbar_init(s + uint32_t(offsetof(Bars, bsf)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, bfull1)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, mma_lo)) + 8u * i, 1u);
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
  __device__ __forceinline__ uint32_t bsf(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, bsf)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t bfull1(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, bfull1)) + 8u * i;
  }
  __device__ __forceinline__ uint32_t mma_lo(uint32_t i) const {
    return s + uint32_t(offsetof(Bars, mma_lo)) + 8u * i;
  }
};
__device__ __forceinline__ BarAddrs bar_addrs(const Bars *b) { return BarAddrs{smem_u32(b)}; }

// ---- B stage geometry: stage st at the B stage base + st x kBStageBytes (codes, K block 1 at +
//   kKblkBytes, then the scale rows at + kPageSfOff) ----
// The MMA N of a pass of ntok tokens (a multiple of 8, at least 16; a multiple of 16 would pad the
// passes of B 9 / 11 / 13 / 15 by 8 columns).
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 7) & ~7; }
struct BGeo {
  static constexpr uint32_t kStages = uint32_t(kBStages), kShift = 1u;
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return b + st * kBStageBytes + kPageSfOff;
  }
};
// The SFB bank (tensor memory column) of B item bitem in pass_mainloop: four banks by bitem & 3 at
// kTmemSfb .. kTmemSfb + 32 (columns [288, 320): the two B stages' banks [288, 304) and [304, 320),
// which no other unit-phase role uses), so that the SFB write of page j + 2 (after its scale rows,
// refilled once page j's first four MMAs completed, produce_pass) never lands in the bank page j's
// last four MMAs may still read: bank (j + 2) & 3 was last read by page j - 2, whose MMAs completed
// before page j's first-half commit (mma_lo) that the refill waited (tcgen05.commit tracks every
// earlier MMA of the issuing thread).
constexpr uint32_t kSfbBanks = 4;
static_assert(kTmemSfb + kSfbBanks * kTmemSfBank <= kTcTmemCols &&
                  kSfbBanks == 2u * uint32_t(kBStages),
              "four SFB banks inside the allocation");
__device__ __forceinline__ uint32_t sfb_bank_col(uint32_t bitem) {
  return kTmemSfb + (bitem & (kSfbBanks - 1u)) * kTmemSfBank;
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
// kPageBytes) through the ring, one bulk copy per page (splitting a page into several copies only
// adds issue cost).
__device__ __forceinline__ void produce_a(Producer &prod, const uint8_t *pages, int j0, int j1) {
#pragma unroll 1
  for (int j = j0; j < j1; ++j)
    prod.page(pages + size_t(j) * kPageBytes, kPageBytes);
}
// Producer warp 0 (ptid 0..31, converged; one elected lane issues the copies): the B stage of page
// j of the pass (the stage is free once the retire lane released its previous page, or, for the
// in-pass refills, once the caller observed the previous page's sfa and mma phases). The caller has
// made the image rows visible to the async proxy (operand_fence after its acquire of the image's
// counter).
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j, bool wait_empty = true) {
  using G = BGeo;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), use = bs.bitem >> G::kShift;
  if (wait_empty) // (in-pass refills: the caller observed the stage's previous page's sfa phase and
                  // MMA commit instead)
    mbar_wait_spin(bars.bempty(stage), (use & 1u) ^ 1u);
  const uint32_t full = bars.bfull(stage), sfull = bars.bsf(stage), dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
  // the scale rows first, on their own barrier (the scale feed waits for them only), then the two K
  // blocks of codes, by the whole producer warp 0 (ptid 0..31, converged): every lane waited the
  // stage's release (bempty; the in-pass refills of the on-commit path, of the general path with
  // prefetched >= 1: the caller's sfa and mma waits of the stage's previous page instead), one
  // elected lane issues the scale rows on sfull, then K block 0 on full (bfull) and K block 1 on
  // bfull1 (the MMA lane waits it before the page's last four MMAs only)
  static_assert(kBRowBytes == 2u * 128u + 8u,
                "a B row: two K blocks of 128 code bytes and 8 scale bytes");
  bstage_elect3(
      sfull, full, bars.bfull1(stage), G::sf(bstage_s, stage),
      img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u, dst,
      img.codes + (size_t(2 * page) * size_t(img.ncap) + size_t(img.tok0)) * 128, dst + kKblkBytes,
      img.codes + (size_t(2 * page + 1) * size_t(img.ncap) + size_t(img.tok0)) * 128, rows * 128u);
  ++bs.bitem;
}
// The in-pass refill of a B stage in two parts (produce_pass, b_first):
// issue_b_lo (the scale rows on bsf, K block 0 on bfull) once the caller observed page j's sfa
// phase (the scale warps' reads of the stage's scale rows) and its mma_lo phase (the commit of its
// first four MMAs, the readers of K block 0), issue_b_hi (K block 1 on bfull1, then the stage
// count) once it observed the page's mma phase (all eight MMAs, the readers of K block 1). The same
// three copies, bytes and barriers as issue_b's bstage_elect3, in the same order.
__device__ __forceinline__ void issue_b_lo(const BarAddrs &bars, uint32_t bstage_s,
                                           const UnitBState &bs, const BImage &img, int j) {
  using G = BGeo;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
  bstage_elect_lo(bars.bsf(stage), bars.bfull(stage), G::sf(bstage_s, stage),
                  img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8, rows * 8u,
                  G::codes(bstage_s, stage),
                  img.codes + (size_t(2 * page) * size_t(img.ncap) + size_t(img.tok0)) * 128,
                  rows * 128u);
}
__device__ __forceinline__ void issue_b_hi(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                           const BImage &img, int j) {
  using G = BGeo;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
  bstage_elect_hi(bars.bfull1(stage), G::codes(bstage_s, stage) + kKblkBytes,
                  img.codes + (size_t(2 * page + 1) * size_t(img.ncap) + size_t(img.tok0)) * 128,
                  rows * 128u);
  ++bs.bitem;
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// All four producer warps, one pass: pages `prefetched` .. npages - 1 of the unit through the ring,
// producer warp 0 filling the B stages: both stages at once after gate() (the image's readiness and
// operand_fence), then B_{j + 2} right before page j + prefetched enters the ring (prefetched >= 1:
// b_first below; right after it when prefetched = 0) (both wait for the MMAs of page j: the slot of
// page j + prefetched is freed by them when prefetched = kRingSlots, the B stage of page j + 2 by
// them always; a B fill never precedes the arrival on a page the MMAs it waits for depend on, so
// there is no cycle for any prefetched >= 0). Pages 0 .. prefetched - 1 were issued by the caller
// (produce_a) ahead of the pass; the scale feed of every page waits for the retirement of the
// slot's previous page (item - 4, pass_mainloop), whatever prefetched is. prefetched <= npages: the
// consumers take exactly npages ring items per pass, so a caller that issued more pages than the
// unit has (a 2-page unit after a 4-page prefetch) desynchronizes the ring and hangs.
template <class Gate>
__device__ __forceinline__ void
produce_pass(Producer &prod_in, UnitBState &bs, const BarAddrs &bars_in, uint32_t bstage_s,
             const uint8_t *pages, int npages, int prefetched, const BImage &img, Gate &&gate) {
  // the pass's shared addresses (the unit barriers, the B stages, the ring's slots and barriers)
  // pinned in registers for this pass (identity shuffles, opaque to ptxas; every producer warp is
  // converged here): its loop addresses them from those registers instead of re-deriving the CTA's
  // shared window (S2R SR_CgaCtaId, then the adds) after the sfa / mma waits of every in-pass
  // refill. A pass-local Producer copy carries them (the caller's keeps its own; only the item
  // count is written back), so nothing pinned outlives the pass. The same addresses.
  const int pin_lane = prod_in.ptid & 31;
  const BarAddrs bars{__shfl_sync(0xffffffffu, bars_in.s, pin_lane)};
  bstage_s = __shfl_sync(0xffffffffu, bstage_s, pin_lane);
  Producer prod = prod_in;
  prod.ring.ring_s = __shfl_sync(0xffffffffu, prod_in.ring.ring_s, pin_lane);
  prod.ring.full_s = __shfl_sync(0xffffffffu, prod_in.ring.full_s, pin_lane);
  prod.ring.empty_s = __shfl_sync(0xffffffffu, prod_in.ring.empty_s, pin_lane);
  constexpr int kAhead = int(BGeo::kStages); // B stages issued at the gate
  // the B lane is producer warp 0 (one elected lane issues): once page j's readers completed it
  // issues B_{j + kAhead} (the shallower operand queue, kAhead pages) ahead of the A page j +
  // prefetched when b_first. The A pages of a pass are producer warp 1's copies (Producer::page:
  // the ones ahead of the pass and those of a pass with prefetched < kRingSlots; page_refill from
  // ptid 32: the on-commit path's in-pass refills). B first needs prefetched >= 1: page j's A was
  // then issued at an earlier iteration (or ahead of the pass), so the wait of B_{j + kAhead} for
  // page j's MMAs never depends on this iteration's A page (and no wait of the B lane depends on a
  // copy only producer warp 1 issues later: warp 1 issues a page after the ring-empty wait of its
  // slot, or on the on-commit path after page j's sfa and mma phases, which need only earlier
  // pages).
  // b_lane: the whole producer warp 0 (issue_b: converged)
  const bool b_lane = prod.ptid < 32, b_first = prefetched > 0;
  // in-pass refills on the MMA commit: page j's commit (mma[slot], phase item >> 2: every ring item
  // of the unit phases is a unit page) is observed directly by the refilling producer warps
  // (warp 0: the B stages; warp 1: the on-commit path's A pages) instead of the retire lane's
  // relays (bempty, ring empty). The refilling threads acquire both kinds of readers of page j's
  // ring slot and B stage themselves: the scale warps' generic reads of the scale rows through
  // sfa(slot) (each scale warp arrives after its reads of the page's and the stage's scale rows)
  // and the MMAs through their commit. The retire lane still arrives bempty / empty (after the same
  // two waits) for the waits outside the pass. The in-pass refills do not wait for the retire lane;
  // its back-pressure is the MMA lane's wait on the slot's ring empty phase of item - 4 before the
  // page's commit (pass_mainloop): commit(j + 4) follows the retire lane's observation of
  // commit(j), so the retire lane is never two phases behind on a slot's mma; and the scale warps'
  // wait on the same empty phase before their sfa arrival of page j + 4, so it is never two phases
  // behind on a slot's sfa either.
  const uint32_t item0 = prod.item - uint32_t(prefetched); // ring item of page 0 of the pass
  const bool on_commit = prefetched == kRingSlots;
  if (b_lane) {
    gate();
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      if (i < npages)
        issue_b(bars, bstage_s, bs, img, i);
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    const bool refill_b = b_lane && j + kAhead < npages, refill_a = j + prefetched < npages;
    // the general path's B refills (b_first) wait page j's sfa and mma phases on the B lane itself,
    // as the on-commit path does, instead of the stage's bempty phase, which the retire lane
    // arrives only after its own waits of the same two phases (one relay less ahead of B_{j +
    // kAhead}; the bempty arrivals stay, for the waits outside the pass: a pass's first two
    // stages). The same readers are acquired (the scale warps' release of the page's and the
    // stage's scale rows through sfa, the MMAs through their commit). The B lane is at most one
    // phase behind on these barriers: the slot's next phases belong to page j + 4, whose MMAs need
    // B_{j + 4}, which this lane issues only after this wait; the retire lane's back-pressure (the
    // MMA lane's and the scale warps' waits on the slot's ring empty phase of item - 4) is
    // unaffected. Liveness: page j's sfa and mma phases depend only on page j's operands, issued
    // earlier (A ahead of the pass or at iteration j - prefetched, B_j at iteration j - kAhead or
    // at the gate).
    // the B lane's in-pass refill in two parts: the stage's scale rows and K block 0 once page j's
    // scale rows were read (sfa) and its first four MMAs, the readers of K block 0, completed
    // (mma_lo: the MMA lane's commit after them, pass_mainloop); K block 1 once all eight completed
    // (mma, below). The B lane's bs.bitem is page j + kAhead's B item here, so page j's stage is
    // bs.bitem & 1 and its use (bs.bitem >> 1) - 1. Liveness: mma_lo of page j depends only on page
    // j's A page, scale feed and K block 0 (issued at an earlier iteration or at the gate); the
    // stage's next mma_lo phase (page j + 2) needs the K block 0 issued below, so this wait never
    // sees two phases.
    static_assert(kAhead == 2, "the split refill: B_{j + 2} reuses page j's stage");
    const bool split = b_first && refill_b; // the B lane (warp 0, converged; refill_b implies
                                            // b_lane)
    if (split) {
      const uint32_t slot_j = (item0 + uint32_t(j)) & (kRingSlots - 1),
                     par_j = ((item0 + uint32_t(j)) >> 2) & 1u;
      mbar_wait_spin(bars.sfa(slot_j), par_j);
      mbar_wait_spin(bars.mma_lo(bs.bitem & 1u), ((bs.bitem >> 1) & 1u) ^ 1u);
      issue_b_lo(bars, bstage_s, bs, img, j + kAhead);
    }
    // the on-commit path's A refill of page j + prefetched is producer warp 1's (below), so the B
    // lane waits here only for its own refill (refill_a implies refill_b on the B lane: prefetched
    // = kRingSlots > kAhead)
    static_assert(kRingSlots > kAhead,
                  "an on-commit A refill (page j + 4) implies the B refill of page j + kAhead");
    if ((on_commit && refill_b && prod.ptid < 32) || (!on_commit && b_first && refill_b)) {
      // the generic readers of page j's slot and B stage (the scale warps: the page's and the
      // stage's scale rows) made their release arrivals on sfa(slot) after those reads: acquired
      // here, so the refills follow an explicit consumer-release edge of every generic reader; the
      // MMAs (async proxy readers) through their commit
      const uint32_t slot_j = (item0 + uint32_t(j)) & (kRingSlots - 1),
                     par_j = ((item0 + uint32_t(j)) >> 2) & 1u;
      if (!split) // (the split refill's lanes waited it above)
        mbar_wait_spin(bars.sfa(slot_j), par_j);
      mbar_wait_spin(bars.mma(slot_j), par_j);
    }
    if (b_lane && b_first && j + kAhead < npages)
      issue_b_hi(bars, bstage_s, bs, img, j + kAhead);
    if (j + prefetched < npages) {
      // on-commit path: producer warp 1 (ptid 32 .. 63, converged) acquires page j's two kinds of
      // readers of the ring slot itself - the scale warps' release of the page's scale rows (sfa)
      // and the MMAs through their commit (mma) - and its lane 0 issues the A refill of page j +
      // prefetched into the slot, so the A and B copies of a page leave from two warps. Liveness:
      // page j's sfa and mma phases depend only on page j's operands, issued earlier; the slot's
      // next phases belong to page j + 4, whose A copy this warp issues only after this wait, so it
      // is at most one phase behind. The same copy, bytes, barrier arrivals (kProducerWarps on the
      // full barrier) and slot as Producer::page.
      if (on_commit && prod.ptid >= 32 && prod.ptid < 64) {
        const uint32_t slot_j = (item0 + uint32_t(j)) & (kRingSlots - 1),
                       par_j = ((item0 + uint32_t(j)) >> 2) & 1u;
        mbar_wait_spin(bars.sfa(slot_j), par_j);
        mbar_wait_spin(bars.mma(slot_j), par_j);
      }
      if (on_commit)
        prod.page_refill(pages + size_t(j + prefetched) * kPageBytes, kPageBytes, 32);
      else
        prod.page(pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    }
    if (b_lane && !b_first && j + kAhead < npages)
      issue_b(bars, bstage_s, bs, img, j + kAhead, !on_commit);
  }
  if (!b_lane)
    bs.bitem += uint32_t(npages);
  prod_in.item = prod.item;
}

// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
  uint32_t pass; // passes on the accumulator barriers (pass_mainloop) completed so far by this CTA:
                 // the parity of acc_full / acc_free
  uint32_t ph; // bit s: parity of the next mma / sfa phase of ring slot s (unit pages the slot has
               // held, mod 2)
};
// The K32 steps' shared memory descriptors are the step-0 descriptors plus the steps' address
// offsets in 16-B units (step k at + (k >> 2) x kKblkBytes + (k & 3) x 32 B): shared memory
// addresses stay below kDynamicSmemBytes + 4 KiB (static) < 2^18 and a page's offsets below 1,040
// 16-B units, so the 14-bit start address field (address >> 4 < 15,000) never carries: the same
// descriptor bits as the descriptor of the step's address. The instruction descriptors are step
// 0's with the step's scale-factor ids (k & 3) or-ed in (idesc_kn: the same bits).
static_assert(((kDynamicSmemBytes + 4096u) >> 4) + (kKblkBytes + 3u * 32u) / 16u < (1u << 14) &&
                  idesc_kn(3, 96) == (idesc_kn(0, 96) | (3u << 4) | (3u << 29)) &&
                  idesc_kn(2, 128) == (idesc_kn(0, 128) | (2u << 4) | (2u << 29)),
              "K32 step descriptors as offsets of the step-0 descriptors");
// Two alternating accumulators: pass p accumulates into columns [128 (p & 1), 128 (p & 1) + 128)
// (the pass's accumulator barrier index accb = p & 1), so pass p's first MMA waits only for the
// release (acc_free) of pass p - 2, the previous user of its accumulator, and its MMAs overlap pass
// p - 1's epilogue reads of the other one.
// No accumulation chain is longer than kChainPages pages (64 K32 steps): a pass of more pages (the
// OPROJ kh = 0 units, 9 .. 11 pages; ia_tp7m_oproj.cuh) accumulates pages 0 .. kChainPages - 1 in
// its accumulator and pages kChainPages .. npages - 1 in the second chain's accumulator kTmemAccX
// [384, 512) (its first MMA with the accumulate flag 0); its epilogue adds the two in FP32, RN, in
// chain order (consume_kh0). Every PROJ and OPROJ kh = 1 pass has at most kChainPages pages, and a
// CTA runs at most one pass of more per launch (one OPROJ unit per CTA and launch), so kTmemAccX
// needs no barrier of its own: its readers of a launch (the kh = 0 epilogue's tcgen05.ld and wait)
// precede the next launch's MMAs.
constexpr int kChainPages = 8;
constexpr uint32_t kTmemAccX = 384;
static_assert(kTmemAccX >= kTmemSfb + kSfbBanks * kTmemSfBank &&
                  kTmemAccX + uint32_t(kNPass) <= kTcTmemCols &&
                  kTmemAccX % uint32_t(kNPass) == 0 && kChainPages * kKSteps == 64 &&
                  unit_geom::kQkMainUnitPages <= kChainPages &&
                  unit_geom::kQkTailUnitPages <= kChainPages,
              "the second chain's accumulator above the SFB banks inside the allocation; the PROJ "
              "units' chains within kChainPages pages");
__device__ __forceinline__ uint32_t acc_col(uint32_t accb) {
  return kTmemAcc + accb * uint32_t(kNPass);
}
static_assert((idesc_kn(0, 80) | 0x20000010u) == idesc_kn(1, 80) &&
                  (idesc_kn(0, 80) | 0x40000020u) == idesc_kn(2, 80) &&
                  (idesc_kn(0, 80) | 0x60000030u) == idesc_kn(3, 80) &&
                  (kKblkBytes + 1u * 32u) / 16u == 1026u && (kKblkBytes + 3u * 32u) / 16u == 1030u,
              "unit4_elect_lo's step constants");
// Four MMAs of one K block of a page, issued by the whole converged warp: the lane elect.sync
// elects from the full mask issues them (the warp is converged at every call, so it is the same
// lane every time, and the commits it makes with unit_commit_elect track exactly its own MMAs).
// alo / blo: the low words of the K-major 128-byte-swizzle shared memory descriptors of the page
// and the B stage (desc_sw128_lo: start address, LBO unused (1); the constant high word
// kDescSw128Hi = SBO 8 rows x 128 B, version 1, layout 2 (128-B swizzle), as an immediate); step k
// < 4 adds 2 k to both low words (shared memory below 2^18, so the low word never carries) and
// or-s its scale-factor id into id0; acc0 is the first MMA's accumulate flag. The second K block's
// four: alo / blo + kKblkBytes / 16, sfa / sfb + 4, acc0 = 1. Only 32-bit operands, for ptxas to
// place on the uniform datapath.
constexpr uint32_t kDescSw128Hi = (1024u >> 4) | (1u << 14) | (2u << 29);
__host__ __device__ constexpr bool desc_sw128_hi_check() {
  return kDescSw128Hi ==
         uint32_t(((uint64_t(1024u >> 4) << 32) | (uint64_t(1) << 46) | (uint64_t(2) << 61)) >> 32);
}
__device__ __forceinline__ uint32_t desc_sw128_lo(uint32_t addr) {
  return ((addr & 0x3FFFFu) >> 4) | (1u << 16);
}
__device__ __forceinline__ void unit4_elect_lo(uint32_t d, uint32_t alo, uint32_t blo, uint32_t id0,
                                               uint32_t sfa, uint32_t sfb, uint32_t acc0) {
  asm volatile(
      "{\n\t.reg .pred e, f, t;\n\t.reg .b32 la, lb, i;\n\t.reg .b64 a, b;\n\t"
      "setp.ne.b32 f, %6, 0;\n\tsetp.eq.b32 t, 0, 0;\n\t"
      "elect.sync _|e, 0xffffffff;\n\t"
      "mov.b64 a, {%1, %7};\n\tmov.b64 b, {%2, %7};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, %3, [%4], [%5], f;\n\t"
      "add.u32 la, %1, 2;\n\tadd.u32 lb, %2, 2;\n\tor.b32 i, %3, 0x20000010;\n\t"
      "mov.b64 a, {la, %7};\n\tmov.b64 b, {lb, %7};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [%4], [%5], t;\n\t"
      "add.u32 la, %1, 4;\n\tadd.u32 lb, %2, 4;\n\tor.b32 i, %3, 0x40000020;\n\t"
      "mov.b64 a, {la, %7};\n\tmov.b64 b, {lb, %7};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [%4], [%5], t;\n\t"
      "add.u32 la, %1, 6;\n\tadd.u32 lb, %2, 6;\n\tor.b32 i, %3, 0x60000030;\n\t"
      "mov.b64 a, {la, %7};\n\tmov.b64 b, {lb, %7};\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], a, b, i, [%4], [%5], t;\n\t}" ::
          "r"(d),
      "r"(alo), "r"(blo), "r"(id0), "r"(sfa), "r"(sfb), "r"(acc0), "n"(kDescSw128Hi)
      : "memory");
}
// A commit by the lane elect.sync elects from the full mask (the converged warp of unit4_elect_lo).
__device__ __forceinline__ void unit_commit_elect(uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar_s)
      : "memory");
}
// All 256 consumer threads: the main loop of one pass of a unit of npages pages (scale feed, MMAs,
// retire), then the wait for the pass's accumulator; the state is advanced to the pass end (the
// caller runs the epilogue and arrives acc_free). Returns the accumulator barrier index of the
// pass. The scale warps' ring full and bsf waits poll with tc_bar_wait, the retire lane's mma wait
// with mbar_wait_spin (their ring empty / sfa waits also with mbar_wait_spin); no wait polls with a
// back-off (tc_bar_wait has no __nanosleep: the slot cycle latency, copy -> scales -> MMAs ->
// retire -> refill, bounds the page rate, so no lane on that chain sleeps). retire_bar / retire_at
// (OPROJ kh = 0 only; 0 / -1: none): the retire lane arrives once on retire_bar right after its
// ring-empty arrival for page retire_at (pages retire in order, so every page <= retire_at has
// retired then).
__device__ __forceinline__ uint32_t pass_mainloop(Consumer &cons_in, UnitCState &cs,
                                                  const BarAddrs &bars_in, uint32_t bstage_s,
                                                  uint32_t tmem, int npages, int lane, int warp,
                                                  int nmma = kNPass, uint32_t retire_bar = 0u,
                                                  int retire_at = -1) {
  using G = BGeo;
  // the pass's shared addresses (the unit barriers, the B stages, the ring's slots and barriers)
  // pinned in registers for this pass (identity shuffles, opaque to ptxas; every consumer warp is
  // converged here), so the scale feed's and the retire lane's per-page waits, scale-row loads and
  // arrivals address them from those registers instead of re-deriving the CTA's shared window (S2R
  // SR_CgaCtaId, then the adds) on the page chain; a pass-local Consumer copy carries them (only
  // the item count is written back), so nothing pinned outlives the pass. The same addresses.
  const BarAddrs bars{__shfl_sync(0xffffffffu, bars_in.s, lane)};
  bstage_s = __shfl_sync(0xffffffffu, bstage_s, lane);
  Consumer cons = cons_in;
  cons.ring.ring_s = __shfl_sync(0xffffffffu, cons_in.ring.ring_s, lane);
  cons.ring.full_s = __shfl_sync(0xffffffffu, cons_in.ring.full_s, lane);
  cons.ring.empty_s = __shfl_sync(0xffffffffu, cons_in.ring.empty_s, lane);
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
      // The page landed, then (below) its B stage's scale rows. The earlier readers of their banks
      // completed: implied, since the producer refills a ring slot only after it observed the
      // previous page's MMAs complete, and a B stage's scale rows only after the previous page's
      // first four MMAs completed (mma_lo; the split refill) or all of them, which follows every
      // MMA of the page two B items earlier, the last reader of the SFB bank (four banks by B item,
      // sfb_bank_col)
      // (tcgen05.commit: directly for the in-pass refills - the on-commit path's A pages and B
      // stages, the general path's B stages - through the retire lane's empty / bempty arrivals
      // otherwise), and the full phases this warp acquires follow those copies. The A page usually
      // lands well before its B stage: its scale rows go into the slot's SFA bank first, so that
      // only the B stage's scale rows follow the B stage's landing (the page chain: B scales land
      // -> SFB -> MMAs).
      // back-pressure of the scale feed on the retire lane: before anything of this page (so before
      // its sfa arrival below), this warp waits until the retire lane retired the slot's previous
      // page (item - 4: its ring empty arrival, made after its sfa and mma waits of that page; the
      // producer's wait_empty parity, true at once for the first ring cycle), so sfa(slot) never
      // completes a phase the retire lane has not yet waited and the retire lane's parity wait
      // cannot alias two phases. Placed ahead of the page's full wait (whose A page is refilled
      // only after the commit of item - 4) so that its poll overlaps that wait instead of
      // lengthening the page's scale chain. Liveness: retire(item - 4) waits only for sfa(item - 4)
      // (arrived by this warp in an earlier iteration or pass) and the MMA commit of item - 4,
      // neither of which waits for this warp
      mbar_wait_spin(cons.ring.empty_s + slot * 8u, ((item >> 2) & 1u) ^ 1u);
      tc_bar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
      tc_fence_after();
      const uint32_t sa = cons.ring.ring_s + slot * kRingSlotBytes + kPageSfOff;
      uint32_t va[8], vb[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 xa = lds_64(sa + uint32_t(32 * c + lane) * 8u);
        va[c] = xa.x;
        va[4 + c] = xa.y;
      }
      tmem_st_x8(tmem + quarter + kTmemSfa + slot * kTmemSfBank, va);
      tc_bar_wait(bars.bsf(stage), use & 1u); // the B stage's scale rows landed
      tc_fence_after();
      const uint32_t sb = G::sf(bstage_s, stage);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint2 xb = lds_64(sb + uint32_t(32 * c + lane) * 8u);
        vb[c] = xb.x;
        vb[4 + c] = xb.y;
      }
      tmem_st_x8(tmem + quarter + sfb_bank_col(bitem), vb); // four banks by B item
      tc_st_wait();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bars.sfa(slot));
        mbar_arrive(bars.sfb(stage));
      }
      ph ^= 1u << slot;
    }
  } else if (warp == 7) {
    // (consumer warp 7, SM sub-partition 3: not the sub-partition of scale warp 0 and producer warp
    // 0, the B refill issuer) the MMAs: the whole warp runs the loop converged (every lane the
    // same waits), one elect.sync lane issues the MMAs and commits (unit4_elect_lo /
    // unit_commit_elect). The loop's inputs, the same on every lane of the warp, through full-warp
    // reduxes and the MMA descriptors as 32-bit low words (unit4_elect_lo), so ptxas forms more of
    // the operands on the uniform datapath; the same values, waits and MMAs.
    __syncwarp();
    constexpr uint32_t kAll = 0xffffffffu;
    const uint32_t tm = __reduce_max_sync(kAll, tmem);
    const uint32_t u_item0 = __reduce_max_sync(kAll, item0),
                   u_bitem0 = __reduce_max_sync(kAll, bitem0);
    const uint32_t u_ring_s = __reduce_max_sync(kAll, cons.ring.ring_s),
                   u_full_s = __reduce_max_sync(kAll, cons.ring.full_s),
                   u_empty_s = __reduce_max_sync(kAll, cons.ring.empty_s),
                   u_bstage_s = __reduce_max_sync(kAll, bstage_s);
    const BarAddrs ubars{__reduce_max_sync(kAll, bars.s)};
    const uint32_t u_np = __reduce_max_sync(kAll, uint32_t(npages)),
                   u_nmma = __reduce_max_sync(kAll, uint32_t(nmma));
    const uint32_t u_pass = __reduce_max_sync(kAll, pass), u_accb = u_pass & 1u;
    uint32_t u_ph = __reduce_max_sync(kAll, ph);
    // Two accumulators (acc_col): pass p overwrites accumulator p & 1, last written by pass p - 2,
    // so its first MMA waits until every consumer warp read pass p - 2 out (acc_free of pass p - 2:
    // barrier p & 1, its completion number (p - 2) >> 1); pass p - 1's epilogue reads the other
    // accumulator.
    if (u_pass > 1u)
      mbar_wait_spin(ubars.acc_free(u_accb), ((u_pass - 2u) >> 1) & 1u);
    tc_fence_after();
#pragma unroll 1
    for (uint32_t j = 0; j < u_np; ++j) {
      const uint32_t item = u_item0 + j, slot = item & (kRingSlots - 1);
      const uint32_t bitem = u_bitem0 + j, stage = bitem & (G::kStages - 1u),
                     use = bitem >> G::kShift;
      // the page's operands (warp-uniform, from the reduxed inputs) ahead of its waits
      const uint32_t page_s = u_ring_s + slot * kRingSlotBytes;
      const uint32_t stage_s = G::codes(u_bstage_s, stage);
      const uint32_t sfa = tm + kTmemSfa + slot * kTmemSfBank;
      const uint32_t sfb = tm + sfb_bank_col(bitem); // the scale feed's bank of this B item
      // sfa(slot) completes once the four scale-feed warps stored both the page's SFA bank and its
      // B item's SFB bank (each arrives after its tcgen05.wait::st of both), so the stage's sfb
      // barrier needs no wait here. The MMAs read the A page (a bulk copy into the ring slot) and
      // the B stage's codes (bulk copies): the issuing warp waits both copies' barriers itself
      // (ring full, bfull). The A page usually landed long before (the ring runs kRingSlots pages
      // ahead), so its wait comes first, while the scale feed still works on the page.
      mbar_wait_spin(u_full_s + slot * 8u, (item >> 2) & 1u);
      mbar_wait_spin(ubars.sfa(slot), (u_ph >> slot) & 1u);
      mbar_wait_spin(ubars.bfull(stage), use & 1u);
      tc_fence_after();
      // back-pressure on the retire lane: the page's commit waits until the retire lane observed
      // the commit of the slot's previous page (item - 4: its ring empty arrival; the producer's
      // wait_empty parity, true at once for item < 4). With the in-pass refills on the MMA commit
      // nothing else orders the retire lane, and its parity wait on mma[slot] for page item - 4
      // must not see the slot's next commit first; this wait, between the page's MMAs (which only
      // read the landed operands and accumulate in TMEM) and its commit (the only arrival on
      // mma[slot]), makes commit(item) follow retire(item - 4), so the retire lane is at most one
      // ring cycle behind
      // every lane (the warp is converged): the elected lane issues the page's MMAs and its
      // commits; the first K block's four MMAs once the stage's K block 0 landed (bfull, waited
      // above), the second's after bfull1 (the stage's K block 1 copy): the page's eight MMAs in K
      // order, from the descriptors' low words (desc_sw128_lo, with the constant high word
      // kDescSw128Hi)
      const uint32_t dalo = desc_sw128_lo(page_s), dblo = desc_sw128_lo(stage_s);
      static_assert(desc_sw128_hi_check(), "the 128-B swizzle descriptor's high word");
      const uint32_t id0 = idesc_kn(0, int(u_nmma));
      // pages 0 .. kChainPages - 1 into the pass's accumulator, the pages after them into
      // kTmemAccX, each chain's first page with the accumulate flag 0
      const uint32_t dacc =
          tm + (j < uint32_t(kChainPages) ? acc_col(u_accb) : kTmemAccX); // warp-uniform
      const uint32_t acc0 = j == 0u || j == uint32_t(kChainPages) ? 0u : 1u;
      unit4_elect_lo(dacc, dalo, dblo, id0, sfa, sfb, acc0);
      // the first K block's readers released: the B lane refills the stage's scale rows and K
      // block 0 for page j + 2 on this commit (produce_pass), while the second K block's MMAs
      // below still read K block 1 and this page's SFB bank (the refill's scale rows go to bank
      // (bitem + 2) & 3)
      unit_commit_elect(ubars.mma_lo(stage));
      mbar_wait_spin(ubars.bfull1(stage), use & 1u);
      tc_fence_after();
      unit4_elect_lo(dacc, dalo + kKblkBytes / 16u, dblo + kKblkBytes / 16u, id0, sfa + 4u,
                     sfb + 4u, 1u);
      mbar_wait_spin(u_empty_s + slot * 8u, ((item >> 2) & 1u) ^ 1u);
      unit_commit_elect(ubars.mma(slot));
      __syncwarp();
      u_ph ^= 1u << slot;
    }
    unit_commit_elect(ubars.acc_full(u_accb)); // the lane that issued the pass's MMAs
    __syncwarp();
  } else if (warp == 5) {
    if (lane == 0) {
      // retire: the ring slot and the B stage of each page once its MMAs completed
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        const uint32_t stage = (bitem0 + uint32_t(j)) & (G::kStages - 1u);
        // the scale warps' release of the page's (and its B stage's) scale rows, then the MMAs'
        // commit: the retire lane's arrivals below carry an explicit edge from every reader of the
        // slot and the stage
        mbar_wait_spin(bars.sfa(slot), (ph >> slot) & 1u);
        mbar_wait_spin(bars.mma(slot), (ph >> slot) & 1u);
        mbar_arrive(bars.bempty(stage)); // the B refill first: the pass's page chain
        mbar_arrive_count(cons.ring.empty_s + slot * 8u, uint32_t(kConsumerThreads));
        if (j == retire_at)
          mbar_arrive(retire_bar);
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
  cons_in.item = item0 + uint32_t(npages);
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
                                             Epi &&epi, int lane, int warp, int nmma = kNPass) {
  const uint32_t accb = pass_mainloop(cons, cs, bars, bstage_s, tmem, npages, lane, warp, nmma);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + acc_col(accb);
  const int row = 32 * (warp & 3) + lane;
  // both 32-token chunks of the warp read out first, then the accumulator released (the next pass's
  // first MMA waits for it), then the callback on the registers: the same values, the stores after
  // the release
  const int tok0 = 64 * (warp >> 2), tok1 = tok0 + 32;
  float v0[32], v1[32];
  if (tok0 < ntok) // warp-uniform
    tmem_ld_x32(acc_s + uint32_t(tok0), v0);
  if (tok1 < ntok)
    tmem_ld_x32(acc_s + uint32_t(tok1), v1);
  tc_ld_wait();
  pass_acc_release(bars, accb, lane);
  if (tok0 < ntok)
    epi(row, tok0, min(32, ntok - tok0), v0);
  if (tok1 < ntok)
    epi(row, tok1, min(32, ntok - tok1), v1);
}
// The bf16 staging image of the staged epilogue (consume_kh0, ia_tp7m_oproj.cuh): token-major
// [64 tokens][128 rows] bf16 (16 KiB at staging_s, 16-B aligned), one 64-token group at a time; its
// record hook rec(tok0 = 64 g, n = the group's tokens, staging_s, tid) runs on all 256 consumer
// threads between two consumer barriers (token tok0 + t of the group at staging_s + 256 t, row r at
// + 2 r).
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
  // the values of tokens i, i + 1 through one cvt.rn.bf16x2 (each half the RN conversion of its
  // value: the same bits as two single conversions), then each half to its token's staging row
#pragma unroll
  for (int i = 0; i < 32; i += 2) {
    const uint32_t pr = pack_bf16x2(v[i], v[i + 1]);
    if (tok0 + i < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(pr & 0xffffu))
                   : "memory");
    if (tok0 + i + 1 < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i + 1) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(pr >> 16))
                   : "memory");
  }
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
