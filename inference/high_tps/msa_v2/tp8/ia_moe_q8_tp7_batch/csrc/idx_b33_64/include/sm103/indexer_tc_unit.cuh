#pragma once
// The tcgen05 projection unit engine of the index kernel (namespace m3idxtc::attn::unit; index
// PROJ: 128-row weight tiles of [Wq; Wk] over split K ranges, the call's tokens as N): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call. The tokens are the N dimension of the MMA, taken at most 128 at a time (a pass); the MMA
// shape is M128 x N x K32 (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with
// one UE8M0 scale per row and K32 block), N = the pass's tokens rounded up to 8 (mma_n): only N,
// the bulk-copy sizes of the token operand and the epilogue range follow the token count, and
// column n of the result depends on token n alone.
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// indexer_tc_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image staged in the op scratch with the same geometry ([kblk 2][token
//       128][128 B] + [token 128][8 B]) from the image's K-block-major columns (codes
//       [kblk][ncap][128 B], scales [page][ncap][8 B]) by three 1-D bulk copies of ntok rows each;
//       three stages: two at op scratch [0, 67,584), the third in the bytes of ring slot 3 (the
//       ring uses slots 0 .. 2, m3idxtc::kRingSlots = 3), op scratch offset kBStage2Off.
// Tensor memory (columns of the CTA's 512-column allocation): the accumulator [0, 128) (lane =
// weight row, column = token), three SFA banks [256, 280) (8 columns per ring slot), three SFB
// banks [280, 304) (8 columns per B stage). A bank holds, for the page's two groups of four K32
// blocks, the four-column scale layout of the MMA (column c of a group = the scale words of rows 32
// c .. 32 c + 31, the same words in every lane quarter; the MMA's scale-factor ids select the byte
// = the K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its
// SFA from lane quarter q, column q, and the SFB of token group g from lane quarter q, column g, so
// every quarter holds all four SFB columns and its own SFA column; the full copy in every quarter
// is the superset that serves both.
//
// Roles (consumer warps 0..7, producer warps 8..11 = ptid 0..127):
//   producer, the kRingProducerWarps = 1 ring warp (producer warp 0): its lane 0 issues the
//     first kRingSlots A pages into the ring (produce_a_split), the retire lane issuing the rest
//     (AFeed); its lane kBFillPtid = 1 fills the B stages: all three stages after the gate, then in
//     step j of the pass B_{j + 3} (produce_pass; it waits only for the MMAs of page j);
//   consumer warps 0..3: the scale factors of each page into the banks as the page and its B stage
//     land, at most the ring depth ahead of the MMAs (a bank is rewritten only after the MMAs of
//     its previous page retired), and each completed page into the pass's running sum;
//   in the pass (consume_pass_promote_plain): consumer warp 6 lane 0 (kMmaWarp): the MMAs
//     (eight per page, page j on accumulator j & 1) and the commit of each page (mma[slot]);
//     consumer warp 7 lane 0 (kRetireWarp): retires each page once mma[slot] completed (B stage
//     empty, then the ring page j + kRingSlots into the retired slot: the AFeed); consumer warps 4
//     and 5: the caller's idle hook (default NoIdle: none); all eight consumer warps: the epilogue
//     of the pass (tcgen05.ld of 32-token column chunks into registers, the running sum plus the
//     last page, the caller's callback per (row, chunk)).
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
// The pass (register callback epilogue): consume_pass_promote_plain (the promoted accumulation on
// the plain protocol: the index PROJ's pass).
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
constexpr uint32_t kBStageBytes = kPageBytes;
constexpr int kBStages = int(unit_geom::kBStagesUnit); // B stages of the plain unit phase
constexpr uint32_t kBStageOff = unit_geom::kBStageOff;
constexpr uint32_t kBStageEnd = unit_geom::kBStageEnd; // the two op-scratch stages end here
// the third B stage: the bytes of ring slot m3idxtc::kRingSlots (= 3) of the ring region, which
// follows the op scratch (offset from the op scratch base)
constexpr uint32_t kBStage2Off = m3ia::kOpScratchBytes + uint32_t(kRingSlots) * kRingSlotBytes;
static_assert(kBStages == 3 && unit_geom::kBStages == 2 &&
                  kBStageEnd == kBStageOff + 2u * kBStageBytes && kBStageEnd <= kOpScratchBytes &&
                  kBStageOff % 1024 == 0 && unit_geom::kScratchEnd <= kOpScratchBytes &&
                  kBStage2Off % 1024 == 0 &&
                  kBStage2Off + kBStageBytes <= m3ia::kOpScratchBytes + m3ia::kRingBytes,
              "two B stages at the start of the op scratch, the third in ring slot 3");
constexpr uint32_t kTmemAcc = unit_geom::kTmemAcc, kTmemSfa = unit_geom::kTmemSfa,
                   kTmemSfb = unit_geom::kTmemSfb, kTmemSfBank = unit_geom::kTmemSfBank;
static_assert(kTmemAcc + kNPass <= kTmemSfa &&
                  kTmemSfa + uint32_t(kRingSlots) * kTmemSfBank == kTmemSfb &&
                  kTmemSfb + uint32_t(kBStages) * kTmemSfBank == unit_geom::kTmemEnd &&
                  unit_geom::kTmemEnd <= kTcTmemCols,
              "tensor memory: accumulator, three SFA banks, three SFB banks");
constexpr uint32_t kIdescBase = unit_geom::kIdescBase;
__host__ __device__ constexpr uint32_t idesc_k(int k) { return unit_geom::idesc_k(k); }
// The same descriptor with another MMA N (a multiple of 8 up to kNPass). The tensor core's FP32
// accumulation of a column is not documented to be bitwise the same for every N, so qk is not
// claimed bitwise across N.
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

// ---- barriers (15, static shared memory of the kernel) ----
struct Bars {
  uint64_t bfull[kBStages];  // count 1 + tx: ptid kBFillPtid's arrive.expect_tx, completed by the
                             // stage's two code copies (its scale rows land on sfb)
  uint64_t bempty[kBStages]; // count 1: the retire lane, once the MMAs of the stage's page retired
  uint64_t sfa[kRingSlots];  // count 4: lane 0 of consumer warps 0..3 (the scale feed), the page's
                             // SFA bank (the slot's) and SFB bank (the stage's) are written
  uint64_t sfb[kBStages];    // count 1 + tx: the B stage's scale rows landed (ptid kBFillPtid's
                             // arrive.expect_tx, completed by the stage's scale copy)
  uint64_t mma[kRingSlots];  // count 1: tcgen05.commit of the page's eight MMAs
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 15, "unit mbarriers: bfull[3] bempty[3] sfa[3] sfb[3] mma[3]");
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
#pragma unroll
  for (int i = 0; i < kBStages; ++i) {
    mbar_init(s + uint32_t(offsetof(Bars, bfull)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, bempty)) + 8u * i, 1u);
    mbar_init(s + uint32_t(offsetof(Bars, sfb)) + 8u * i, 1u);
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

// The widest call the whole-range engine runs as compact passes; every call of this instance is
// wider (SegRange::kNMin > kCompactTokens, indexer_batch_proj.cuh), so it has no compact pass.
constexpr int kCompactTokens = 64;
// The MMA N of a pass of ntok tokens (a multiple of 8, at least 16: kind::mxf8f6f4 with
// cta_group::1 and M = 128 takes N = 8 .. 256 in steps of 8).
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 7) & ~7; }
// ---- B stage geometry ----
struct BGeo {
  static constexpr uint32_t kStages = uint32_t(kBStages), kKblkPitch = kKblkBytes;
  // stages 0, 1 in the op scratch, stage 2 in ring slot 3 (b = the op scratch base + kBStageOff)
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return st < 2u ? b + st * kBStageBytes : b - kBStageOff + kBStage2Off;
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return codes(b, st) + kPageSfOff;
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
                  // the image's), ntok a multiple of 8, <= kNPass
};

// ---- producer side ----
struct UnitBState {
  uint32_t bitem; // B stages filled so far by this CTA
};
// The plain pass's first ring pages (the ring warp at the CTA's entry; lane 0 issues): each page's
// scale rows on the slot's scale barrier (Ring::sfull) ahead of its codes on the slot's full
// barrier, as the retire lane issues the later pages (AFeed), so that the scale feed can write the
// page's SFA bank while its codes are still in flight. The slots are free: these are the ring's
// first items of the call and the ring region is unused before PROJ.
constexpr uint32_t kPageSfBytes = unit_geom::kPageSfBytes;
static_assert(kPageSfOff + kPageSfBytes == kPageBytes && kRingProducerWarps == 1,
              "a page's scale rows follow its codes; one ring producer warp (full count 1)");
__device__ __forceinline__ void produce_a_split(Producer &prod, const uint8_t *pages, int j0,
                                                int j1) {
#pragma unroll 1
  for (int j = j0; j < j1; ++j) {
    const uint32_t slot = prod.item % uint32_t(kRingSlots);
    if (prod.ptid == 0) {
      const uint32_t dst = prod.ring.ring_s + slot * kRingSlotBytes;
      const uint8_t *src = pages + size_t(j) * kPageBytes;
      const uint32_t sfull = prod.ring.sfull(slot), full = prod.ring.full_s + slot * 8u;
      mbar_arrive_expect_tx(sfull, kPageSfBytes);
      bulk_g2s_hint(dst + kPageSfOff, src + kPageSfOff, kPageSfBytes, sfull, prod.policy);
      mbar_arrive_expect_tx(full, kPageCodes);
      bulk_g2s_hint(dst, src, kPageCodes, full, prod.policy);
    }
    ++prod.item;
  }
}
// One thread (ptid kBFillPtid): the B stage of page j of the pass (free once the retire lane
// released its previous page). The caller has made the image rows visible to the async proxy
// (operand_fence after its acquire of the image's counter).
// The stage's scale rows first, on the stage's sfb barrier (so that the scale feed can write the
// SFB bank while the codes are still in flight), then its two K blocks' codes on bfull.
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j) {
  using G = BGeo;
  const uint32_t stage = bs.bitem % G::kStages, use = bs.bitem / G::kStages;
  mbar_wait(G::bempty(bars, bstage_s, stage), (use & 1u) ^ 1u);
  const uint32_t full = G::bfull(bars, bstage_s, stage), dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
  const uint8_t *sf_src = img.sf + (size_t(page) * size_t(img.ncap) + size_t(img.tok0)) * 8;
  const uint32_t sfull = G::sfb(bars, bstage_s, stage);
  mbar_arrive_expect_tx(sfull, rows * 8u);
  bulk_g2s(G::sf(bstage_s, stage), sf_src, rows * 8u, sfull);
  mbar_arrive_expect_tx(full, rows * 256u);
#pragma unroll
  for (int q = 0; q < 2; ++q)
    bulk_g2s(dst + uint32_t(q) * G::kKblkPitch,
             img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
             rows * 128u, full);
  ++bs.bitem;
}
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// The ring warp, one pass: ptid kBFillPtid fills the B stages, all kAhead = 3 stages at once after
// gate() (the image's readiness and operand_fence), then in step j B_{j + 3}, which waits only for
// the MMAs of page j (they free its stage); the MMAs of page j need page j and B_j, issued in
// earlier steps, at the gate or by the retire lane, so there is no cycle. The ring pages are not
// issued here: pages 0 .. min(kRingSlots, npages) - 1 by the caller (produce_a_split) ahead of the
// pass, the later ones by the consumers' retire lane (AFeed, consume_pass_promote_plain), each into
// the slot whose page it has just retired, so no ring page waits for an empty-barrier hop. The
// consumers take exactly npages ring items per pass, so a caller that issued more pages than the
// unit has (a 2-page unit after a 3-page prefetch) desynchronizes the ring and hangs. The warp's
// other lanes wait for the B lane at the warp barrier at the end.
template <class Gate>
__device__ __forceinline__ void produce_pass(Producer &prod, UnitBState &bs, const BarAddrs &bars,
                                             uint32_t bstage_s, int npages, const BImage &img,
                                             Gate &&gate) {
  constexpr int kAhead = int(BGeo::kStages); // B stages issued at the gate
  const bool b_lane = prod.ptid == kBFillPtid;
  if (b_lane) {
    gate();
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      if (i < npages)
        issue_b(bars, bstage_s, bs, img, i);
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (b_lane && j + kAhead < npages)
      issue_b(bars, bstage_s, bs, img, j + kAhead);
  }
  if (!b_lane)
    bs.bitem += uint32_t(npages);
  __syncwarp(); // the ring warp's other lanes wait here for the B lane (no divergent spin)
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
// The eight MMAs of one page into tmem + kTmemAcc: ring slot page_s, B stage stage_s, banks sfa /
// sfb; first: the page's first MMA overwrites the accumulator (the page's chain starts).
__device__ __forceinline__ void issue_page(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                           uint32_t sfa, uint32_t sfb, bool first,
                                           int nmma = kNPass) {
  const uint32_t acc = tmem + kTmemAcc;
  // the page's descriptor words once: K32 step k adds its byte offset / 16 to the start address
  // field (bits 0-13 of the low word; the operand addresses plus offsets stay below 2^18, so the
  // field never carries) and its scale factor ids to the instruction descriptor (disjoint bits)
  const uint64_t da = desc_sw128(page_s), db = desc_sw128(stage_s);
  const uint32_t da_lo = uint32_t(da), db_lo = uint32_t(db);
  const uint64_t da_hi = da & ~uint64_t(0xffffffffu), db_hi = db & ~uint64_t(0xffffffffu);
  const uint32_t id0 = idesc_kn(0, nmma);
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    mma_mx(acc, da_hi | uint64_t(da_lo + (kstep_off(k) >> 4)),
           db_hi | uint64_t(db_lo + (kstep_off_b(k) >> 4)),
           id0 | (uint32_t(k & 3) << 4) | (uint32_t(k & 3) << 29), sfa + 4u * uint32_t(k >> 2),
           sfb + 4u * uint32_t(k >> 2), uint32_t(!first || k > 0));
}
static_assert(m3ia::kDynamicSmemBytes <= 232448u && 232448u + 1024u < (1u << 18),
              "every shared address of a CTA (its 228 KiB window) is below 2^18: the descriptor's "
              "start address field (bits 0-13, address / 16) takes a step offset without carry");
static_assert((idesc_kn(3, 96) == (idesc_kn(0, 96) | (3u << 4) | (3u << 29))) &&
                  (idesc_kn(2, 128) == (idesc_kn(0, 128) | (2u << 4) | (2u << 29))),
              "the K32 step's scale factor ids are disjoint bits of the instruction descriptor");
// The retire lane's ring feed of the pass (mandatory: consume_pass_promote_plain traps without it):
// once page j's MMAs completed (mma[slot], the slot's every reader done: the scale feed read its
// scales before its sfa arrival, which the MMA issue waited for), the retire lane issues page j +
// kRingSlots of the unit into that slot itself, in two parts with the ring producer's L2
// evict_first policy: the page's scale rows (arrive.expect_tx on the slot's scale barrier
// Ring::sfull + one bulk copy), then its codes (arrive.expect_tx on the slot's full barrier + one
// bulk copy); pages 0 .. kRingSlots - 1 were issued the same way by the ring warp at the CTA's
// entry (proj_produce_unit_first -> produce_a_split: min(kRingSlots, npages) pages). The ring's
// second barrier array therefore holds the slots' scale barriers and no empty barrier is arrived on
// or awaited (the ring carries this one pass per call, its barriers are initialised at every call's
// entry and serve no other phase). The pages are layer constants (no grid writes them), so the
// copies need no acquire.
struct AFeed {
  const uint8_t *pages; // the unit's weight pages (page j at pages + j x kPageBytes)
  uint64_t policy;      // the L2 cache-hint policy of the ring copies (evict_first)
};
// Barrier wait of the scale-feed and retire roles: a tight spin (kPoll) or the back-off poll (the
// slot cycle latency, copy -> scales -> MMAs -> retire -> refill, bounds the page rate, so the
// lanes on that chain do not sleep).
// The plain pass's single-lane roles: the MMA issue on consumer warp 6 and the page retirement
// on warp 7 (lane 0 each; SM sub-partitions 2 and 3, warp w running on sub-partition w % 4), apart
// from the ring producer (warp 8) and the scale feed of lane quarter 0 (warp 0) on sub-partition 0;
// warps 4 and 5 run the caller's idle hook.
constexpr int kMmaWarp = 6, kRetireWarp = 7;
static_assert(kMmaWarp >= 4 && kRetireWarp >= 4 && kMmaWarp != kRetireWarp &&
                  kMmaWarp < kConsumerWarps && kRetireWarp < kConsumerWarps,
              "the single-lane roles are consumer warps outside the scale feed (warps 0 .. 3)");
// The mainloop's idle consumer warps (4 and 5): no work by default.
struct NoIdle {
  __device__ __forceinline__ void operator()(int, int) const {}
};
template <int kPoll> __device__ __forceinline__ void role_wait(uint32_t bar, uint32_t parity) {
  if constexpr (kPoll != 0)
    mbar_wait(bar, parity);
  else
    tc_bar_wait(bar, parity);
}
// ---- promoted accumulation ----
// The tensor core adds every MMA's result into the FP32 accumulator with truncation toward zero, so
// the K32 steps of a unit in one accumulator would carry the bias and the rounding error of one
// truncated chain of that length (14 pages, 112 steps, in a unit of this instance). The promoted
// pass (consume_pass_promote_plain) bounds that chain to one page: page j's eight K32 steps go
// into accumulator j & 1 (its first MMA overwriting it); once its MMAs completed (the page's commit
// on mma[slot]) the scale-feed warps load it, add it with round-to-nearest into the running sum of
// the pass kept in tensor memory (((p0 + p1) + p2) + ..., one ld / add / st per 32-token chunk)
// and release the accumulator for page j + 2 (read[j & 1]); the epilogue adds the pass's last page
// itself. The sum lives in tensor memory so that a 128-token pass needs no 128 registers per
// thread. Barriers (PromoteBars in the caller's dynamic shared memory): read[a] (count 4, lane 0 of
// the scale-feed warps once that page entered the sum -- for a pass's last page, once the
// epilogue's loads of it completed, so that every page arrives exactly once; the issue lane waits
// for it before the first MMA of the next page on a; parity = ((pages on a so far) & 1) ^ 1);
// full[a], initialized with them, has no arrival in this pass (every page's chain completes with
// the page's commit). The page count (chunk, one per page) runs across the passes of a launch (the
// caller keeps it), so the parities follow the barriers' completion counts.
constexpr uint32_t kTmemAcc1 = unit_geom::kTmemAcc1; // the second accumulator [128, 256)
constexpr uint32_t kTmemSum = unit_geom::kTmemSum;   // the running sum of the pass [304, 432)
static_assert(kTmemAcc1 + kNPass <= kTmemSfa && kTmemSum + kNPass <= kTcTmemCols,
              "promoted accumulation: two accumulators below the scale banks, the running sum "
              "above them, inside the allocation");
struct PromoteBars {
  uint64_t full[2];
  uint64_t read[2];
};
constexpr uint32_t kPromoteBarBytes = uint32_t(sizeof(PromoteBars));
static_assert(unit_geom::kPromoteBarOff + kPromoteBarBytes <= unit_geom::kStagingOff,
              "the promotion barriers' op scratch window");
// One thread; the caller fences the initialization (mbar_fence_init) and synchronizes the consumers
// before use.
__device__ __forceinline__ void init_promote_bars(uint32_t s) {
  mbar_init(s + uint32_t(offsetof(PromoteBars, full)), 1u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, full)) + 8u, 1u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, read)), 4u);
  mbar_init(s + uint32_t(offsetof(PromoteBars, read)) + 8u, 4u);
}
// One thread, once every consumer thread has passed its last wait on them: the shared memory may be
// repurposed.
__device__ __forceinline__ void inval_promote_bars(uint32_t s) {
#pragma unroll
  for (int i = 0; i < int(kPromoteBarBytes / 8); ++i)
    mbar_inval(s + 8u * uint32_t(i));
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
// accumulation on the plain pass's protocol (each page's and each B stage's scale rows on their own
// barriers, the retire lane's ring feed AFeed, the MMA issue on kMmaWarp, the retirement on
// kRetireWarp, the caller's idle work on consumer warps 4 and 5). Page j is one truncated chain of
// its eight K32 steps on accumulator j & 1 (its first MMA overwrites it; the MMA issue waits on
// read[j & 1] for page j - 2 to have entered the sum); once page j's MMAs completed (mma[slot]) the
// scale-feed warps, after feeding page j + 1, add it with round-to-nearest into the pass's FP32
// running sum in tensor memory (((c0 + c1) + c2) + ...); the epilogue adds the last page and calls
// epi(row, tok0, n, v) per (weight row, 32-token chunk) with the chunk's n <= 32 result columns
// (warp w: rows 32 (w & 3) + lane, tokens 64 (w >> 2) ..). The arithmetic is the whole-range
// engine's promoted pass: per page one chain of eight K32 steps, the chains summed in page order.
// Every page's chain completes with the page's commit, so no commit arrives on the promotion
// barriers (only the generic read[] arrivals and waits). pbar_s: the PromoteBars; chunk: the
// launch's chunk count so far (advanced by the pass).
template <int kPoll, class Epi, class Idle = NoIdle>
__device__ __forceinline__ void
consume_pass_promote_plain(Consumer &cons, UnitCState &cs, const BarAddrs &bars, uint32_t pbar_s,
                           uint32_t &chunk, uint32_t bstage_s, uint32_t tmem, int npages, int ntok,
                           Epi &&epi, int tid, int lane, int warp, int nmma, const Idle &idle,
                           const AFeed &afeed) {
  using G = BGeo;
  // the plain protocol's scale barriers are completed only by the split page copies of the AFeed
  if (afeed.pages == nullptr)
    __trap();
  const uint32_t item0 = cons.item, bitem0 = cs.bitem, c0 = chunk;
  uint32_t ph = cs.ph;
  const uint32_t quarter = uint32_t(warp & 3) * 32u << 16;
  const auto read_bar = [&](uint32_t gc) {
    return pbar_s + uint32_t(offsetof(PromoteBars, read)) + 8u * (gc & 1u);
  };
  const auto acc_of = [&](uint32_t gc) { return tmem + ((gc & 1u) ? kTmemAcc1 : kTmemAcc); };
  if (warp < 4) {
    // page c's chain into the running sum once its MMAs completed (the slot's bit of ph flipped
    // by its feed: the wait is for the page's commit); the accumulator is released as soon as its
    // loads completed. Per 32-token chunk the accumulator's and the sum's columns under one wait;
    // the stores of the sum drain meanwhile (the next page's loads of the sum, and the epilogue,
    // wait for them first).
    const auto promote = [&](int c) {
      const uint32_t gc = c0 + uint32_t(c);
      const uint32_t slot = (item0 + uint32_t(c)) % uint32_t(kRingSlots);
      role_wait<(kPoll >= 2)>(bars.mma(slot), ((ph >> slot) & 1u) ^ 1u);
      tc_fence_after();
      tc_st_wait(); // the previous page's stores of the sum completed
      const uint32_t acc_s = acc_of(gc) + quarter, sum_s = tmem + kTmemSum + quarter;
#pragma unroll 1
      for (int t0 = 0; t0 < ntok; t0 += 32) {
        float s[32], v[32];
        tmem_ld_x32(acc_s + uint32_t(t0), v);
        if (c > 0)
          tmem_ld_x32(sum_s + uint32_t(t0), s);
        tc_ld_wait();
        if (t0 + 32 >= ntok) {
          tc_fence_before();
          __syncwarp();
          if (lane == 0)
            mbar_arrive(read_bar(gc));
        }
        if (c > 0) {
#pragma unroll
          for (int i = 0; i < 32; ++i)
            v[i] = __fadd_rn(s[i], v[i]);
        }
        tmem_st_x32(sum_s + uint32_t(t0), v);
      }
    };
    // scale factors: lane quarter = warp (the plain feed: scale rows on their own barriers), then
    // the previous page's
    // chain into the sum
#pragma unroll 1
    for (int j = 0; j < npages; ++j) {
      const uint32_t item = item0 + uint32_t(j), slot = item % uint32_t(kRingSlots);
      const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem % G::kStages,
                     use = bitem / G::kStages;
      const uint32_t par = (ph >> slot) & 1u;
      role_wait<(kPoll >= 2)>(cons.ring.sfull(slot), (item / uint32_t(kRingSlots)) & 1u);
      role_wait<(kPoll >= 2)>(bars.mma(slot), par ^ 1u); // the slot's previous page retired
      role_wait<(kPoll >= 2)>(G::sfb(bars, bstage_s, stage), use & 1u);
      role_wait<(kPoll >= 2)>(G::bempty(bars, bstage_s, stage),
                              (use & 1u) ^ 1u); // the stage's previous page retired its bank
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
      tmem_st_x8x2_wait(tmem + quarter + kTmemSfa + slot * kTmemSfBank, va,
                        tmem + quarter + G::sfb_col(stage), vb);
      tc_fence_before();
      __syncwarp();
      if (lane == 0)
        mbar_arrive(bars.sfa(slot)); // one arrival for both banks of the page
      ph ^= 1u << slot;
      if (j > 0)
        promote(j - 1);
    }
    tc_st_wait(); // the tensor memory sum is complete for the epilogue's loads on every warp
    tc_fence_before();
  } else if (warp == kMmaWarp) {
    if (lane == 0) {
      // the MMAs: page j on accumulator j & 1 once page j - 2 entered the sum
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item % uint32_t(kRingSlots);
        const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem % G::kStages,
                       use = bitem / G::kStages;
        const uint32_t gc = c0 + uint32_t(j), uses = gc >> 1;
        mbar_wait(cons.ring.full_s + slot * 8u, (item / uint32_t(kRingSlots)) & 1u);
        mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
        mbar_wait(G::bfull(bars, bstage_s, stage), use & 1u);
        if (uses > 0)
          mbar_wait(read_bar(gc), (uses - 1u) & 1u);
        tc_fence_after();
        // issue_page adds kTmemAcc (0) to its tensor-memory base: the base is the page's
        // accumulator; first = true: the page's first MMA overwrites it
        issue_page(acc_of(gc) - kTmemAcc, cons.ring.ring_s + slot * kRingSlotBytes,
                   G::codes(bstage_s, stage), tmem + kTmemSfa + slot * kTmemSfBank,
                   tmem + G::sfb_col(stage), true, nmma);
        tc_commit(bars.mma(slot));
        ph ^= 1u << slot;
      }
    }
    __syncwarp();
  } else if (warp == kRetireWarp) {
    if (lane == 0) {
      // retire (the plain retirement): the B stage, then the ring page j + kRingSlots
      // into the slot of page j once its MMAs completed and its scale readers arrived
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item % uint32_t(kRingSlots);
        const uint32_t stage = (bitem0 + uint32_t(j)) % G::kStages;
        role_wait<(kPoll >= 1)>(bars.sfa(slot), (ph >> slot) & 1u);
        role_wait<(kPoll >= 1)>(bars.mma(slot), (ph >> slot) & 1u);
        mbar_arrive(G::bempty(bars, bstage_s, stage));
        if (j + kRingSlots < npages) {
          const uint32_t dst = cons.ring.ring_s + slot * kRingSlotBytes;
          const uint8_t *src = afeed.pages + size_t(j + kRingSlots) * kPageBytes;
          const uint32_t sfull = cons.ring.sfull(slot), full = cons.ring.full_s + slot * 8u;
          mbar_arrive_expect_tx(sfull, kPageSfBytes);
          bulk_g2s_hint(dst + kPageSfOff, src + kPageSfOff, kPageSfBytes, sfull, afeed.policy);
          mbar_arrive_expect_tx(full, kPageCodes);
          bulk_g2s_hint(dst, src, kPageCodes, full, afeed.policy);
        }
        ph ^= 1u << slot;
      }
    }
    __syncwarp();
  } else {
    // warps 4 and 5 (no mainloop role): the caller's idle work (whole warps, touching no memory,
    // tensor memory or barrier the unit uses)
    idle(warp, lane);
    __syncwarp();
  }
  // every warp: the same final slot parities (the loops flip the same bits)
  if (warp >= 4) {
    ph = cs.ph;
#pragma unroll 1
    for (int j = 0; j < npages; ++j)
      ph ^= 1u << ((item0 + uint32_t(j)) % uint32_t(kRingSlots));
  }
  consumer_sync(); // the sum of the pages before the last is complete (its writers fenced it)
  const uint32_t gl = c0 + uint32_t(npages - 1),
                 slot_l = (item0 + uint32_t(npages - 1)) % uint32_t(kRingSlots);
  tc_bar_wait(bars.mma(slot_l), ((ph >> slot_l) & 1u) ^ 1u); // the last page's MMAs completed
  tc_fence_after();
  const PromotePass pp{item0, bitem0, c0, ph, acc_of(gl) + quarter, tmem + kTmemSum + quarter,
                       npages};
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
