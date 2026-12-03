#pragma once
// The tcgen05 projection unit engine of the index kernel (namespace m3idxtc::attn::unit; index
// PROJ: 128-row weight tiles of [Wq; Wk] over split K ranges, the call's tokens as N): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, taken 128 at a time (a pass); the MMA is
// M128 x N x K32 (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with one UE8M0
// scale per row and K32 block), N = 128 in a full pass and, in a compact pass (every call of this
// segment), the pass's token count rounded up to a multiple of 8 (mma_n); column n of the result
// depends on token n alone, so the result does not depend on N.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// indexer_tc_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch with the same geometry ([kblk 2][token
//       128][128 B] + [token 128][8 B]) from the image's K-block-major columns (codes
//       [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok rows each;
//       two stages at op scratch [0, 67,584).
// Tensor memory (columns of the CTA's 512-column allocation): the two accumulators [0, 128) and
// [128, 256) (lane = weight row, column = token), four SFA banks [256, 288) (8 columns per ring
// slot), two SFB banks [288, 304) (8 columns per B stage; a compact pass's four at kTmemSfbC), the
// running sum of the promoted accumulation [304, 432). A bank holds, for the page's two groups of
// four K32 blocks, the four-column scale layout of the MMA (column c of a group = the scale words
// of rows 32 c .. 32 c + 31, the same words in every lane quarter; the MMA's scale-factor ids
// select the byte = the K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q +
// 31) reads its SFA from lane quarter q, column q, and the SFB of token group g from lane quarter
// q, column g, so every quarter holds all four SFB columns and its own SFA column; the full copy in
// every quarter is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, all four warps: the A pages through the ring in page order (Producer::page, one
//     arrival per warp); the B stages after ptid 32's gate: in a full pass lane 0 of producer warp
//     w issues stage w, then ptid 32 issues B_{j + 2} once page j + prefetched entered the ring
//     (produce_pass); in a compact pass lanes 0 and 1 of producer warps 0 and 1 issue the four
//     stages and producer warps 2 and 3 return (produce_pass_c_gate);
//   consumer warps 0..3: the scale factors of each page into the banks as the page and its B stage
//     land (a bank is rewritten only after the MMAs of its previous page retired), and each
//     completed chunk into the running sum (promoted accumulation below);
//   consumer warp 4 lane 0: the MMAs (eight per page, the chunks on alternating accumulators) and
//     the commits (mma[slot] per page); consumer warp 5 lane 0: retires each page once mma[slot]
//     completed (ring empty, B stage empty); all eight consumer warps: the epilogue of the pass
//     (the running sum plus the last chunk, 32-token column chunks into registers, the caller's
//     callback per (row, chunk)).
//   A warp that executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads)
//     never holds a single-thread loop at the same time: the issue and retire lanes run their loops
//     to the end before their warps rejoin for the epilogue.
//
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot: the ring also carries pages that are not unit pages), the promotion
// barriers from the launch's chunk count.
//
// The index PROJ runs every pass with the promoted accumulation and a register callback
// (consume_pass_promote).
#include "indexer_tc_quant.cuh"

#include "indexer_tc_common.cuh"
#include "indexer_tc_layout.h"

namespace m3idxtc {
using namespace m3ia;
namespace attn {
namespace unit {

// Geometry under the engine's short names (indexer_tc_layout.h), bound to the CTA's ring and op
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
// the consumers' ring waits below take the parity (item >> 2) & 1 (the slot's use count mod 2)
static_assert(kRingSlots == 4, "ring phase parity (item >> 2) & 1 assumes four slots");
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
constexpr uint32_t kIdescBase = unit_geom::kIdescBase;
__host__ __device__ constexpr uint32_t idesc_k(int k) { return unit_geom::idesc_k(k); }
// The same descriptor with another MMA N (a multiple of 16 up to kNPass; the result's columns are
// independent of N).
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

// ---- barriers (14, static shared memory of the kernel) ----
struct Bars {
  uint64_t bfull[kBStages];  // count 1 + tx: ptid 32's arrive.expect_tx, completed by the stage's
                             // three copies
  uint64_t bempty[kBStages]; // count 1 + kRingFeedWarps: the retire lane, once the MMAs of
                             // the stage's page retired, and lane 0 of each scale-feed warp after
                             // its warp's generic loads of the stage's scale bytes
  uint64_t
      sfa[kRingSlots];    // count 4: lane 0 of consumer warps 0..3, the slot's SFA bank is written
  uint64_t sfb[kBStages]; // count 4: the same warps, the stage's SFB bank is written
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
// a B stage's (and a ring slot's) consumer release covers both of its readers: the tensor pipe (the
// page's MMAs, through the tcgen05.commit chain the retire lane waits for) and the scale-feed
// warps' generic loads of its scale bytes (their own arrivals, after the loads: the commit chain
// alone is no release edge for generic readers)
constexpr uint32_t kBEmptyArrivals = 1u + kRingFeedWarps;
constexpr uint32_t kRetireRingArrivals = kRingEmptyArrivals - kRingFeedWarps;
static_assert(kConsumerWarps >= int(kRingFeedWarps) && kRingFeedWarps == 4u,
              "the scale feed runs on consumer warps 0 .. 3 (one TMEM lane quarter each)");
static_assert(kBarCount == 14, "unit mbarriers: bfull[2] bempty[2] sfa[4] sfb[2] mma[4]");
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
#pragma unroll
  for (int i = 0; i < kBStages; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, bfull)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, bempty)) + 8u * i, kBEmptyArrivals);
    mbar_init(s + uint32_t(offsetof(Bars, sfb)) + 8u * i, 4u);
  }
#pragma unroll
  for (int i = 0; i < kRingSlots; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, sfa)) + 8u * i, 4u);
    mbar_init(s + uint32_t(offsetof(Bars, mma)) + 8u * i, 1u);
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
};
__device__ __forceinline__ BarAddrs bar_addrs(const Bars *b) { return BarAddrs{smem_u32(b)}; }

// ---- B stage geometry ----
// A call of at most kCompactTokens tokens (one pass of at most 64 tokens) may run its units on four
// compact B stages instead of two: stage s holds the codes [kblk 2][token 64][128 B] at the B stage
// base + 16 KiB s (K block q at + 8 KiB q, every K block 1 KiB aligned for the 128-B swizzle) and
// the scale rows [token 64][8 B] at + 64 KiB + 512 s, i.e. the same 67,584 bytes as the two
// 128-token stages. With four stages every B stage of a short pass is issued at the gate and the
// refill of stage j + 4 has three pages of MMAs to land under (two stages: one). The compact stages
// have their own mbarriers (bfull[4] bempty[4] sfb[4], 96 B at kCBarOff of the op scratch, bytes no
// phase repurposes), initialized for each unit phase that uses them (init_compact_bars: before the
// producers' gate opens), and their SFB banks at tensor memory columns kTmemSfbC.. (above the
// promoted accumulation's running sum). The MMAs of a compact pass take N = mma_n(the pass width)
// (the result columns are independent of N). The B stage counts (UnitBState / UnitCState::bitem)
// restart at 0 with the barriers in each compact phase. A function of the call's token count alone
// (every unit phase of the call agrees on it).
constexpr int kCompactTokens = 64;
constexpr uint32_t kCStages = 4;
constexpr uint32_t kCKblkPitch = uint32_t(kCompactTokens) * 128u; // 8,192
constexpr uint32_t kCStagePitch = 2u * kCKblkPitch;               // 16,384
constexpr uint32_t kCSfOff = kCStages * kCStagePitch;             // 65,536
constexpr uint32_t kCSfPitch = uint32_t(kCompactTokens) * 8u;     // 512
constexpr uint32_t kTmemSfbC = unit_geom::kTmemSfbC;              // 432
constexpr uint32_t kCBarOff = unit_geom::kCBarOff; // 93,792 (op scratch, from the B stage base)
constexpr uint32_t kCBarBytes = 3u * kCStages * 8u;
static_assert(
    kBStageOff == 0 && kCSfOff + kCStages * kCSfPitch == kBStageEnd && kCKblkPitch % 1024u == 0 &&
        kCStagePitch % 1024u == 0 && kCompactTokens <= kNPass,
    "four compact stages fill the bytes of the two 128-token stages, every K block 1 KiB aligned");
static_assert(kTmemSfbC + kCStages * kTmemSfBank <= kTcTmemCols,
              "the compact SFB banks lie inside the allocation");
static_assert(kCBarOff >= unit_geom::kScratchEnd && kCBarOff % 8u == 0 &&
                  kCBarOff + kCBarBytes == unit_geom::kUnitBarEnd,
              "the compact stage barriers lie above the B stages and the staging window");
// The MMA N of a pass of ntok tokens (at least 16): a multiple of 8 (the shapes of kind::mxf8f6f4
// with M = 128 and cta_group::1 take N in steps of 8, PTX ISA Table 39): a pass of 40 or 56 tokens
// (B 5 / 7) runs MMAs of N = 40 / 56; the accumulator columns of the pass's tokens are those of a
// wider N, no padding columns are computed.
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 7) & ~7; }
static_assert(mma_n(40) == 40 && mma_n(56) == 56 && mma_n(64) == 64 && mma_n(8) == 16,
              "N in steps of 8 from 16");
// B stages: stage = item & (kStages - 1), use = item >> kShift, parity = use & 1: kStages must be
// 2^kShift (each stage's barriers advance one phase per use)
static_assert(kBStages == 2 && kCStages == 4,
              "B stage parity: 2 stages (shift 1), 4 compact (shift 2)");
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
};
template <> struct BGeo<true> {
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
  __device__ static __forceinline__ uint32_t bfull(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * st;
  }
  __device__ static __forceinline__ uint32_t bempty(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (kCStages + st);
  }
  __device__ static __forceinline__ uint32_t sfb(const BarAddrs &, uint32_t b, uint32_t st) {
    return b + kCBarOff + 8u * (2u * kCStages + st);
  }
};
// K32 step k of a B stage's K blocks.
template <bool kC> __device__ __forceinline__ uint32_t kstep_off_b(int k) {
  return uint32_t(k >> 2) * BGeo<kC>::kKblkPitch + uint32_t(k & 3) * 32u;
}
// One thread (bstage_s = the B stage base): the compact stage barriers of a unit phase, with the
// counts of their default counterparts (bfull 1 + tx, bempty 1 + kRingFeedWarps, sfb 4); the caller
// fences the initialization (mbar_fence_init) and orders it ahead of the producers' gate and the
// consumers' first waits.
__device__ __forceinline__ void init_compact_bars(uint32_t bstage_s) {
#pragma unroll
  for (uint32_t i = 0; i < kCStages; ++i) {
    mbar_init(BGeo<true>::bfull(BarAddrs{0u}, bstage_s, i), 1u);
    mbar_init(BGeo<true>::bempty(BarAddrs{0u}, bstage_s, i), kBEmptyArrivals);
    mbar_init(BGeo<true>::sfb(BarAddrs{0u}, bstage_s, i), 4u);
  }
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
// kPageBytes) through the ring, one bulk copy per page (more copies per page add issue time and do
// not raise the page rate).
__device__ __forceinline__ void produce_a(Producer &prod, const uint8_t *pages, int j0, int j1) {
#pragma unroll 1
  for (int j = j0; j < j1; ++j)
    prod.page(pages + size_t(j) * kPageBytes, kPageBytes);
}
// One thread (ptid 32): the B stage of page j of the pass (the stage is free once the retire lane
// released its previous page). The image rows are ordered before the copies by ptid 32's gate (its
// acquire of the image's counters, then operand_fence): on ptid 32 itself, or for the gate-time
// stages of the other producer warps' lanes 0 through the producer warps' barrier and their own
// fence.proxy.async.global (produce_pass).
template <bool kC>
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j) {
  using G = BGeo<kC>;
  const uint32_t stage = bs.bitem & (G::kStages - 1u), use = bs.bitem >> G::kShift;
  mbar_wait(G::bempty(bars, bstage_s, stage), (use & 1u) ^ 1u);
  const uint32_t full = G::bfull(bars, bstage_s, stage), dst = G::codes(bstage_s, stage);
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
  ++bs.bitem;
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire. Every NORM writer of the image issues
// fence.proxy.async.global itself before the barrier that precedes its item's release
// (indexer_batch_norm.cuh norm_item); this reader-side fence is kept in addition.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// All four producer warps, one pass: pages `prefetched` .. npages - 1 of the unit through the ring,
// ptid 32 filling the B stages: both stages at once after gate() (the image's readiness and
// operand_fence, on ptid 32), lane 0 of producer warp w issuing stage w after the producer warps'
// barrier, then B_{j + 2} right after page j + prefetched entered the ring (both wait for
// the MMAs of page j: the slot of page j + prefetched is freed by them when prefetched =
// kRingSlots, the B stage of page j + 2 by them always; a B fill never precedes the arrival on a
// page the MMAs it waits for depend on, so there is no cycle for any prefetched >= 0). Pages 0 ..
// prefetched - 1 were issued by the caller (produce_a) ahead of the pass; prefetched >= 2 keeps the
// scale feed of page j + prefetched from waiting for the retirement of page j. prefetched <=
// npages: the consumers take exactly npages ring items per pass, so a caller that issued more pages
// than the unit has (a 2-page unit after a 4-page prefetch) desynchronizes the ring and hangs.
// Compact stages (kC): all four B stages after the gate, then B_{j + 4} right after page j +
// prefetched entered the ring (it waits for the MMAs of page j, the previous use of its stage; the
// same argument excludes a cycle).
template <bool kC = false, class Gate>
__device__ __forceinline__ void produce_pass(Producer &prod, UnitBState &bs, const BarAddrs &bars,
                                             uint32_t bstage_s, const uint8_t *pages, int npages,
                                             int prefetched, const BImage &img, Gate &&gate) {
  constexpr int kAhead = int(BGeo<kC>::kStages); // B stages issued at the gate
  static_assert(kAhead <= kProducerThreads / 32,
                "one producer warp per B stage issued at the gate");
  // the intra-CTA ordering path of the gate-time stage copies (pinned by a static_assert): ptid 32
  // (lane 0 of producer warp 1) runs the gate (relaxed polls of the pass's ticket / stamp words,
  // fence.acquire.gpu, fence.proxy.async.global); every lane that issues a stage at the gate is
  // lane 0 of a producer warp w < kAhead, and all kProducerThreads producer threads pass
  // producer_sync() (bar.sync of the four producer warps) after the gate and before any issue; each
  // issuing lane then executes its own fence.proxy.async.global before its copies. The rows the
  // stages copy are those the gate acquired (a pass is whole requests: static_assert at
  // run_producer_unit, indexer_batch_body.cuh).
  static_assert(kProducerThreads / 32 >= 2 && kProducerThreads % 32 == 0,
                "ptid 32 (lane 0 of producer warp 1) exists; the issuing lanes are lanes 0 of the "
                "producer warps that meet at the producer barrier after ptid 32's gate");
  const bool b_lane = prod.ptid == 32;
  // the gate on ptid 32, then the producer warps' barrier: lane 0 of producer warp w issues B stage
  // w behind its own proxy fence (the stages at the gate in parallel: each bulk copy's issue takes
  // its own time, so one thread issuing all of them serially delays the last stage)
  if (b_lane)
    gate();
  producer_sync();
  const int nfirst = npages < kAhead ? npages : kAhead;
  if ((prod.ptid & 31) == 0 && (prod.ptid >> 5) < nfirst) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    UnitBState one{bs.bitem + uint32_t(prod.ptid >> 5)};
    issue_b<kC>(bars, bstage_s, one, img, prod.ptid >> 5);
  }
  bs.bitem += uint32_t(nfirst);
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (j + prefetched < npages) {
      prod.page(pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    }
    if (b_lane && j + kAhead < npages)
      issue_b<kC>(bars, bstage_s, bs, img, j + kAhead);
  }
  if (!b_lane)
    bs.bitem += uint32_t(npages - nfirst);
}

// The compact pass of a unit whose pages all entered the ring at the kernel's start
// (npages <= kCStages = kRingSlots: every PROJ unit of the segment's calls, static_assert at
// proj_produce_unit), where the pass's only producer work after the ring arrivals (page_rest) is
// the four gate-time B stages: producer warps 2 and 3 return at once (their owner tasks / arrival
// lane start at the entry instead of behind the NORM gate), producer warps 0 and 1 run the gate.
// The intra-CTA ordering path of the gate-time stage copies (pinned by the static_asserts below):
// ptid 32 (lane 0 of producer warp 1) runs the gate (relaxed polls of the pass's ticket / stamp
// words, fence.acquire.gpu, fence.proxy.async.global); the 64 threads of producer warps 0 and 1
// then pass named barrier kGateBar (bar.sync kGateBar, 64) before any issue; lane l < 2 of producer
// warp w < 2 issues B stage 2 w + l (page 2 w + l of the unit, when it exists) behind its own
// fence.proxy.async.global.
constexpr int kGateBar = 3; // named barrier id (0: __syncthreads, 1: consumers, 2: producers)
constexpr int kGateWarps = 2, kGateLanes = 2;
static_assert(kGateWarps * kGateLanes == int(kCStages) && kGateWarps * 32 <= kProducerThreads &&
                  kGateWarps >= 2,
              "two producer warps (ptid 32 among them) meet at kGateBar; two issuing lanes each "
              "cover the four compact B stages");
template <class Gate>
__device__ __forceinline__ void produce_pass_c_gate(Producer &prod, UnitBState &bs,
                                                    const BarAddrs &bars, uint32_t bstage_s,
                                                    int npages, const BImage &img, Gate &&gate) {
  const int w = prod.ptid >> 5, l = prod.ptid & 31;
  if (w >= kGateWarps)
    return; // producer warps 2, 3: no further PROJ work in this pass
  if (prod.ptid == 32)
    gate();
  named_sync(kGateBar, kGateWarps * 32);
  const int j = kGateLanes * w + l;
  if (l < kGateLanes && j < npages) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    UnitBState one{bs.bitem + uint32_t(j)};
    issue_b<true>(bars, bstage_s, one, img, j);
  }
  bs.bitem += uint32_t(npages);
}

// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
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
// ---- promoted accumulation ----
// The tensor core adds every MMA's result into the FP32 accumulator with truncation toward zero, so
// a unit's K32 steps (eight per page) into one accumulator carry the bias and the rounding error of
// a truncated chain of that length. The promoted pass bounds that chain to kSteps MMAs: the K32
// steps of a page go in chunks of kSteps into two alternating accumulators (chunk c into acc[c &
// 1], the chunk's first MMA overwriting it); once a chunk's MMAs completed (tcgen05.commit ->
// full[c & 1]) the scale-feed warps load it, add it with round-to-nearest into the running sum of
// the pass kept in tensor memory (((c0 + c1) + c2) + ..., one ld / add / st per 32-token chunk) and
// release the accumulator for chunk c + 2 (read[c & 1]) while chunk c + 1 accumulates on the other
// one; the epilogue adds the pass's last chunk itself. The sum lives in tensor memory so that a
// 128-token pass needs no 128 registers per thread. Barriers (PromoteBars in the caller's dynamic
// shared memory, initialized once per launch): full[a] (count 1, the commit of a chunk on
// accumulator a that is not its page's last -- a page's last chunk completes with the page's commit
// on mma[slot]; parity = (chunks on a so far) & 1), read[a] (count 4, lane 0 of the scale-feed
// warps once that chunk entered the sum -- for a pass's last chunk, once the epilogue's loads of it
// completed, so that every chunk arrives exactly once; the issue lane waits for it before the first
// MMA of the next chunk on a; parity = ((chunks on a so far) & 1) ^ 1). The chunk index counts
// across the passes of a launch (the caller keeps it), so the parities follow the barriers'
// completion counts.
constexpr uint32_t kTmemAcc1 = unit_geom::kTmemAcc1; // the second accumulator [128, 256)
constexpr uint32_t kTmemSum = unit_geom::kTmemSum;   // the running sum of the pass [304, 432)
static_assert(kTmemAcc1 + kNPass <= kTmemSfa && kTmemSum + kNPass <= kTcTmemCols &&
                  kTmemSum + kNPass <= kTmemSfbC,
              "promoted accumulation: two accumulators below the scale banks, the running sum "
              "above them, inside the allocation");
struct PromoteBars {
  uint64_t full[2];
  uint64_t read[2];
};
constexpr uint32_t kPromoteBarBytes = uint32_t(sizeof(PromoteBars));
static_assert(unit_geom::kPromoteBarOff + kPromoteBarBytes <= kCBarOff,
              "the promotion barriers' op scratch window");
// One thread; the caller fences the initialization (mbar_fence_init) and synchronizes the consumers
// before use.
__device__ __forceinline__ void init_promote_bars(uint32_t s) {
  mbar_init(s + uint32_t(offsetof(PromoteBars, full)), 1u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, full)) + 8u, 1u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, read)), 4u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, read)) + 8u, 4u);
}
// The kSteps MMAs of chunk ci of a page (K32 steps ci kSteps ..) into accumulator acc, the first
// one overwriting it.
template <int kSteps, bool kC = false>
__device__ __forceinline__ void issue_chunk(uint32_t acc, uint32_t page_s, uint32_t stage_s,
                                            uint32_t sfa, uint32_t sfb, int ci, int nmma = kNPass) {
  const int k0 = ci * kSteps;
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    const int k = k0 + i;
    mma_mx(acc, desc_sw128(page_s + kstep_off(k)), desc_sw128(stage_s + kstep_off_b<kC>(k)),
           kC ? idesc_kn(k, nmma) : idesc_k(k), sfa + 4u * uint32_t(k >> 2),
           sfb + 4u * uint32_t(k >> 2), uint32_t(i > 0));
  }
}
// The scale feed of one page by a scale-feed warp (lane quarter = warp): the page's and its B
// stage's scale rows into the slot's SFA bank and the stage's SFB bank once the page and the stage
// landed and their banks' previous pages retired (the scale-feed role of promote_mainloop).
template <bool kC = false>
__device__ __forceinline__ void sf_feed_page(Consumer &cons, const BarAddrs &bars,
                                             uint32_t bstage_s, uint32_t tmem, uint32_t item,
                                             uint32_t bitem, uint32_t ph, int lane, int warp) {
  using G = BGeo<kC>;
  const uint32_t slot = item & (kRingSlots - 1), stage = bitem & (G::kStages - 1u),
                 use = bitem >> G::kShift;
  const uint32_t quarter = uint32_t(warp * 32) << 16;
  tc_bar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u); // the page landed
  tc_bar_wait(bars.mma(slot),
              ((ph >> slot) & 1u) ^ 1u); // the slot's previous page retired its bank
  tc_bar_wait(G::bfull(bars, bstage_s, stage), use & 1u); // the B stage landed
  tc_bar_wait(G::bempty(bars, bstage_s, stage),
              (use & 1u) ^ 1u); // the stage's previous page retired its bank
  tc_fence_after();
  const uint32_t sa = cons.ring.ring_s + slot * kRingSlotBytes + kPageSfOff;
  const uint32_t sb = G::sf(bstage_s, stage);
  uint32_t va[8], vb[8];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint2 xa = lds_64(sa + uint32_t(32 * c + lane) * 8u);
    // a compact stage holds the scales of 64 tokens: the columns of tokens 64.. are not read (MMA N
    // <= 64)
    const uint2 xb =
        (kC && c >= 2) ? make_uint2(0u, 0u) : lds_64(sb + uint32_t(32 * c + lane) * 8u);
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
    mbar_arrive(G::sfb(bars, bstage_s, stage));
    // the consumer release of the warp's generic loads of the slot's and stage's scale bytes
    mbar_arrive(cons.ring.empty_s + slot * 8u);
    mbar_arrive(G::bempty(bars, bstage_s, stage));
  }
}
// State of a promoted pass between its main loop and its epilogue.
struct PromotePass {
  uint32_t item0, bitem0,
      c0;              // ring item, B item and launch chunk index of the pass's first page / chunk
  uint32_t ph;         // slot parities after the pass
  uint32_t acc_last_s; // tensor memory of the pass's last chunk (this warp's lane quarter)
  uint32_t sum_s;      // tensor memory of the running sum (this warp's lane quarter)
  int nchunks;
};
// All 256 consumer threads, the main loop of a promoted pass (scale feed with the promotion of the
// previous page's chunks, the chunked MMAs, retire), then the wait for the pass's last page; the
// epilogue adds the last chunk to the sum and calls promote_finish. The scale-feed warps take, per
// page, the chunks of the previous page but its last ahead of the feed and that last chunk after it
// (the MMAs of the current page wait only for the chunk two before theirs). kIdle: the instance of
// consumer warps 6 / 7 alone (no role in the main loop: they pass to the pass-end barrier, take
// their share of the epilogue and advance the unit state as every warp does), so that a caller may
// run other work on those warps between passes without the main loop's registers.
template <int kSteps, bool kC = false, bool kIdle = false>
__device__ __forceinline__ PromotePass promote_mainloop(Consumer &cons, UnitCState &cs,
                                                        const BarAddrs &bars, uint32_t pbar_s,
                                                        uint32_t chunk, uint32_t bstage_s,
                                                        uint32_t tmem, int npages, int ntok,
                                                        int tid, int lane, int warp) {
  using G = BGeo<kC>;
  static_assert(kSteps > 0 && kKSteps % kSteps == 0 && kKSteps / kSteps <= 2,
                "a page's K32 steps split into one or two chunks (the full barriers' parities "
                "count one commit per page)");
  constexpr int kChunks = kKSteps / kSteps; // chunks per page
  const uint32_t item0 = cons.item, bitem0 = cs.bitem, c0 = chunk;
  const int nchunks = npages * kChunks;
  uint32_t ph = cs.ph;
  const uint32_t quarter = uint32_t(warp & 3) * 32u << 16;
  const auto full_bar = [&](uint32_t gc) {
    return pbar_s + uint32_t(offsetof(PromoteBars, full)) + 8u * (gc & 1u);
  };
  const auto read_bar = [&](uint32_t gc) {
    return pbar_s + uint32_t(offsetof(PromoteBars, read)) + 8u * (gc & 1u);
  };
  const auto acc_of = [&](uint32_t gc) { return tmem + ((gc & 1u) ? kTmemAcc1 : kTmemAcc); };
  // the chunk's completion: a page's last chunk completes with the page's commit (mma[slot], whose
  // slot bit of ph the feed has flipped by then), the others with their own commit on full[a]
  const auto wait_chunk = [&](int c) {
    const uint32_t gc = c0 + uint32_t(c);
    if (c % kChunks == kChunks - 1) {
      const uint32_t slot = (item0 + uint32_t(c / kChunks)) & (kRingSlots - 1);
      mbar_wait(bars.mma(slot), ((ph >> slot) & 1u) ^ 1u);
    } else {
      mbar_wait(full_bar(gc), (gc >> 1) & 1u);
    }
    tc_fence_after();
  };
  const auto release = [&](int c) { // the accumulator's loads completed (tcgen05.wait::ld): the
                                    // next chunk on it may start
    tc_fence_before();
    __syncwarp();
    if (lane == 0)
      mbar_arrive(read_bar(c0 + uint32_t(c)));
  };
  if constexpr (!kIdle) {
    if (warp < 4) {
      // chunk c of the pass (global index c0 + c) into the running sum once its MMAs completed; the
      // accumulator is released as soon as its loads completed. Per 32-token chunk the
      // accumulator's and the sum's columns under one wait; the stores of the sum drain meanwhile
      // (the next chunk's loads of the sum, and the epilogue, wait for them first).
      const auto promote = [&](int c) {
        const uint32_t gc = c0 + uint32_t(c);
        const uint32_t acc_s = acc_of(gc) + quarter, sum_s = tmem + kTmemSum + quarter;
        wait_chunk(c);
        tc_st_wait(); // the previous chunk's stores of the sum completed
#pragma unroll 1
        for (int t0 = 0; t0 < ntok; t0 += 32) {
          float s[32], v[32];
          tmem_ld_x32(acc_s + uint32_t(t0), v);
          if (c > 0)
            tmem_ld_x32(sum_s + uint32_t(t0), s);
          tc_ld_wait();
          if (t0 + 32 >= ntok)
            release(c);
          if (c > 0) {
#pragma unroll
            for (int i = 0; i < 32; ++i)
              v[i] = __fadd_rn(s[i], v[i]);
          }
          tmem_st_x32(sum_s + uint32_t(t0), v);
        }
      };
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        if (j > 0) {
#pragma unroll 1
          for (int ci = 0; ci + 1 < kChunks; ++ci)
            promote((j - 1) * kChunks + ci);
        }
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        sf_feed_page<kC>(cons, bars, bstage_s, tmem, item, bitem0 + uint32_t(j), ph, lane, warp);
        ph ^= 1u << slot;
        if (j > 0)
          promote((j - 1) * kChunks + kChunks - 1);
      }
#pragma unroll 1
      for (int ci = 0; ci + 1 < kChunks; ++ci)
        promote((npages - 1) * kChunks + ci);
      tc_st_wait(); // the tensor memory sum is complete for the epilogue's loads on every warp
      tc_fence_before();
    } else if (warp == 4) {
      if (lane == 0) {
        // the MMAs: per page the chunks in turn, a chunk's accumulator reused once its previous
        // chunk entered the sum
#pragma unroll 1
        for (int j = 0; j < npages; ++j) {
          const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
          const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & (G::kStages - 1u),
                         use = bitem >> G::kShift;
          mbar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
          mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
          mbar_wait(G::bfull(bars, bstage_s, stage), use & 1u);
          mbar_wait(G::sfb(bars, bstage_s, stage), use & 1u);
          tc_fence_after();
          const uint32_t page_s = cons.ring.ring_s + slot * kRingSlotBytes,
                         stage_s = G::codes(bstage_s, stage);
          const uint32_t sfa = tmem + kTmemSfa + slot * kTmemSfBank, sfb = tmem + G::sfb_col(stage);
#pragma unroll 1
          for (int ci = 0; ci < kChunks; ++ci) {
            const uint32_t gc = c0 + uint32_t(j * kChunks + ci), uses = gc >> 1;
            if (uses > 0) {
              mbar_wait(read_bar(gc),
                        (uses - 1u) & 1u); // the accumulator's previous chunk entered the sum
              tc_fence_after();
            }
            issue_chunk<kSteps, kC>(acc_of(gc), page_s, stage_s, sfa, sfb, ci,
                                    kC ? mma_n(ntok) : kNPass);
            if (ci + 1 < kChunks)
              tc_commit(full_bar(gc));
          }
          tc_commit(bars.mma(slot)); // the page's last chunk completes with the page
          ph ^= 1u << slot;
        }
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
          mbar_arrive_count(cons.ring.empty_s + slot * 8u, kRetireRingArrivals);
          mbar_arrive(G::bempty(bars, bstage_s, stage));
          ph ^= 1u << slot;
        }
      }
      __syncwarp();
    }
  } // !kIdle
  if (warp >= 4) {
    ph = cs.ph;
#pragma unroll 1
    for (int j = 0; j < npages; ++j)
      ph ^= 1u << ((item0 + uint32_t(j)) & (kRingSlots - 1));
  }
  consumer_sync(); // the sum of the chunks before the last is complete (its writers fenced it)
  const uint32_t gl = c0 + uint32_t(nchunks - 1),
                 slot_l = (item0 + uint32_t(npages - 1)) & (kRingSlots - 1);
  tc_bar_wait(bars.mma(slot_l), ((ph >> slot_l) & 1u) ^ 1u); // the last page's MMAs completed
  tc_fence_after();
  return PromotePass{item0,  bitem0, c0, ph, acc_of(gl) + quarter, tmem + kTmemSum + quarter,
                     nchunks};
}
// One consumer warp: the pass's result of tokens t0 .. t0 + 31 (this warp's lane quarter's rows) =
// the running sum plus the last chunk, s + v with round-to-nearest. The sum's columns in two halves
// of 16, each added as s + v: the same values and order as one load of 32, with 48 instead of 64
// registers in flight.
__device__ __forceinline__ void promote_result(const PromotePass &pp, int t0, float (&v)[32]) {
  tmem_ld_x32(pp.acc_last_s + uint32_t(t0), v);
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    float s16[16];
    if (pp.nchunks > 1)
      tmem_ld_x16(pp.sum_s + uint32_t(t0 + 16 * hh), s16);
    tc_ld_wait();
    if (pp.nchunks > 1) {
#pragma unroll
      for (int i = 0; i < 16; ++i)
        v[16 * hh + i] = __fadd_rn(s16[i], v[16 * hh + i]);
    }
  }
}
// The end of a promoted pass on every consumer warp. The pass's last chunk arrives on its read
// barrier as well (the scale-feed warps, once their loads of the accumulator completed; the other
// warps' loads precede the caller's barrier before the next pass): every chunk arrives exactly
// once, so the issue lane's count of the chunks on an accumulator stays the barrier's phase.
__device__ __forceinline__ void promote_finish(Consumer &cons, UnitCState &cs, uint32_t pbar_s,
                                               uint32_t &chunk, const PromotePass &pp, int npages,
                                               int tid, int lane, int warp) {
  const uint32_t gl = pp.c0 + uint32_t(pp.nchunks - 1);
  tc_fence_before();
  __syncwarp();
  if (warp < 4 && lane == 0)
    mbar_arrive(pbar_s + uint32_t(offsetof(PromoteBars, read)) + 8u * (gl & 1u));
  cons.item = pp.item0 + uint32_t(npages);
  cs.bitem = pp.bitem0 + uint32_t(npages);
  cs.ph = pp.ph;
  chunk = pp.c0 + uint32_t(pp.nchunks);
}
// All 256 consumer threads, one pass of a unit of npages pages over ntok tokens with the promoted
// accumulation (kSteps K32 steps per truncated chain) and the register epilogue: epi(row, tok0, n,
// v) is called per (weight row, 32-token chunk) with the chunk's n <= 32 result columns v[0 .. n),
// v = the pass's running sum plus its last chunk, on every consumer warp (warp w: rows
// 32 (w & 3) + lane, chunks of the tokens 64 (w >> 2) ..). pbar_s: the PromoteBars; chunk: the
// launch's chunk count so far (advanced by the pass).
template <int kSteps, bool kC = false, bool kIdle = false, class Epi>
__device__ __forceinline__ void
consume_pass_promote(Consumer &cons, UnitCState &cs, const BarAddrs &bars, uint32_t pbar_s,
                     uint32_t &chunk, uint32_t bstage_s, uint32_t tmem, int npages, int ntok,
                     Epi &&epi, int tid, int lane, int warp) {
  const PromotePass pp = promote_mainloop<kSteps, kC, kIdle>(
      cons, cs, bars, pbar_s, chunk, bstage_s, tmem, npages, ntok, tid, lane, warp);
  const int row = 32 * (warp & 3) + lane, tok0 = 64 * (warp >> 2);
#pragma unroll 1
  for (int c = 0; c < 2; ++c) {
    const int t0 = tok0 + 32 * c;
    if (t0 < ntok) { // warp-uniform
      float v[32];
      promote_result(pp, t0, v);
      epi(row, t0, min(32, ntok - t0), v);
    }
  }
  promote_finish(cons, cs, pbar_s, chunk, pp, npages, tid, lane, warp);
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
} // namespace m3idxtc
