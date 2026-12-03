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
//   B = a page of the token image staged in the op scratch with the same geometry ([kblk 2][token
//       128][128 B] + [token 128][8 B]) from the image's K-block-major columns (codes
//       [kblk][ncap][128 B], scales [page][ncap][8 B]) by 1-D bulk copies of ntok rows each;
//       three stages (kBStages): 0, 1 at op scratch [0, 67,584), 2 in the fourth ring slot
//       (kBStage2Off); the layer kernel's OPROJ units copy the codes only (issue_b with_sf =
//       false: their MMAs take the scales from the OPROJ scale preload).
// Tensor memory (columns of the CTA's 512-column allocation): the accumulator [0, 128) (lane =
// weight row, column = token), four SFA banks [256, 288) (8 columns per ring slot), three SFB banks
// [288, 312) (8 columns per B stage); the layer kernel's PROJ phase has its own map (a 256-column
// accumulator and two preloaded scale banks: ia_tp7m_proj.cuh projw), its whole-K OPROJ units the
// per-unit scale banks [128, 368) of the OPROJ scale preload and a second accumulator [384, 512)
// (tp7m_oproj::consume_pass_sf_preload).
// A bank holds, for the page's two groups of four K32 blocks, the four-column scale layout of the
// MMA (column c of a group = the scale words of rows 32 c .. 32 c + 31, the same words in every
// lane quarter; the MMA's scale-factor ids select the byte = the K32 block inside the group). The
// MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its SFA from lane quarter q, column q, and
// the SFB of token group g from lane quarter q, column g, so every quarter holds all four SFB
// columns and its own SFA column; the full copy in every quarter is the superset that serves both.
//
// Roles in the layer kernel (consumer warps 0..7, producer warps 8..11 = ptid 0..127): the PROJ
// phase runs its own 256-token passes (ia_tp7m_proj.cuh phase_proj); the whole-K OPROJ units run
// the split producer (tp7m_oproj::oproj_produce_solo: warp 8 the A pages, warp 9 lane 0, the B
// lane, the gates and B stages) and consume_pass_sf_preload (warps 0..3 the OPROJ scale preload,
// warp 4's elected lane alone waits and issues the MMAs, the staged epilogue on all eight warps,
// then acc_free). No lane retires pages: the MMA commit on mma[slot] releases the ring slot and the
// B stage (the producers and the B lane wait it themselves: Producer::mma_s, issue_b). A warp that
// executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads) never holds a
// single-thread loop at the same time: the issue lane runs its loop to the end before its warp
// rejoins for the epilogue.
//
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot: the ring also carries pages that are not unit pages), the accumulator
// barriers from the pass count.
// Epilogues used by the layer kernel: phase_proj's register epilogue (PROJ, ia_tp7m_proj.cuh: the
// FP32 sums as FP32 partials, EpiStoreF32) and tp7m_oproj::consume_pass_sf_preload's staged
// epilogue (OPROJ whole-K units: 32-token rounds, bf16 staging + RS records).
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
// Three B stages: stages 0, 1 at the start of the op scratch (unit_geom's two), stage 2 in the
// fourth ring slot (the weight ring of the unit phases uses three slots: ia_m3_ring.cuh kASlots).
constexpr int kBStages = int(unit_geom::kBStages) + 1;
constexpr uint32_t kBStageOff = unit_geom::kBStageOff;
constexpr uint32_t kBStageEnd = unit_geom::kBStageEnd; // end of stages 0, 1
constexpr uint32_t kBStage2Off =
    kOpScratchBytes + kASlots * kRingSlotBytes; // from the op scratch base
static_assert(kBStages == 3 && kBStageEnd == kBStageOff + 2u * kBStageBytes &&
                  kBStageEnd <= kOpScratchBytes && kBStageOff % 1024 == 0 &&
                  kBStage2Off % 1024 == 0 && kBStage2Off + kBStageBytes <= kDynamicSmemBytes &&
                  unit_geom::kScratchEnd <= kOpScratchBytes,
              "B stages 0, 1 at the start of the op scratch, stage 2 in the fourth ring slot");
constexpr uint32_t kBRowBytes = unit_geom::kBRowBytes;
constexpr uint32_t kTmemAcc = unit_geom::kTmemAcc, kTmemSfa = unit_geom::kTmemSfa,
                   kTmemSfb = unit_geom::kTmemSfb, kTmemSfBank = unit_geom::kTmemSfBank;
static_assert(kTmemAcc + kNPass <= kTmemSfa &&
                  kTmemSfa + uint32_t(kRingSlots) * kTmemSfBank == kTmemSfb &&
                  kTmemSfb + 2u * kTmemSfBank == unit_geom::kTmemEnd &&
                  kTmemSfb + uint32_t(kBStages) * kTmemSfBank <= kTcTmemCols &&
                  unit_geom::kTmemEnd <= kTcTmemCols,
              "tensor memory: accumulator, four SFA banks, three SFB banks");
// The instruction descriptor of K32 step k with MMA N = n (a multiple of 16 up to 256; the result's
// columns are independent of N).
__host__ __device__ constexpr uint32_t idesc_kn(int k, int n) { return unit_geom::idesc_kn(k, n); }
// The K32 step k of a page (K-major, 128-byte swizzle) starts at + (k >> 2) x kKblkBytes + (k & 3)
// x 32 B.
__device__ __forceinline__ uint32_t kstep_off(int k) {
  return uint32_t(k >> 2) * kKblkBytes + uint32_t(k & 3) * 32u;
}

// ---- barriers (25, static shared memory of the kernel) ----
struct Bars {
  // (the layer kernel's OPROJ B stages complete on the ring's full barrier of the same page --
  // issue_b with ring_full_s --; its PROJ phase uses bfull / bempty / sfa / sfb as its half-slot
  // barriers hfull / hempty and as acc_full / acc_free: ia_tp7m_proj.cuh projw)
  uint64_t bfull[kBStages];  // count 1 + tx: ptid 32's arrive.expect_tx, completed by the stage's
                             // three copies
  uint64_t bempty[kBStages]; // count 1: the retire lane, once the MMAs of the stage's page retired
                             // (no arrival in the layer kernel's OPROJ: its default stages wait the
                             // commit on mma[stage] instead, issue_b)
  uint64_t
      sfa[kRingSlots];    // count 4: lane 0 of consumer warps 0..3, the slot's SFA bank is written
  uint64_t sfb[kBStages]; // count 4: the same warps, the stage's SFB bank is written
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs
  uint64_t acc_full[2];     // count 1: tcgen05.commit of the pass's MMAs
  uint64_t acc_free[2];     // count 8: lane 0 of every consumer warp after its epilogue loads (the
                            // layer's PROJ uses projw::acc_free_bar instead)
  uint64_t pre_full;        // count 1 + tx: the preload lane's arrive.expect_tx (the layer's PROJ:
                            // warp 11 lane 0), completed by a pass's scale preload copies
  uint64_t pre_free; // count 4: lane 0 of consumer warps 0..3 once they read the preloaded scales
  uint64_t pre_ready;  // count 4: the same warps once the pass's scale banks are written (the
                       // layer's PROJ: the small bank)
  uint64_t pre_ready2; // count 4: the same, the second scale bank (the layer's PROJ: the big bank)
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 25, "unit mbarriers: bfull[3] bempty[3] sfa[4] sfb[3] mma[4] "
                               "acc_full[2] acc_free[2] pre_full pre_free "
                               "pre_ready pre_ready2");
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
  mbar_init(s + uint32_t(offsetof(Bars, pre_full)), 1u);
  mbar_init(s + uint32_t(offsetof(Bars, pre_free)), 4u);
  mbar_init(s + uint32_t(offsetof(Bars, pre_ready)), 4u);
  mbar_init(s + uint32_t(offsetof(Bars, pre_ready2)), 4u);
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
  __device__ __forceinline__ uint32_t pre_full() const {
    return s + uint32_t(offsetof(Bars, pre_full));
  }
  __device__ __forceinline__ uint32_t pre_free() const {
    return s + uint32_t(offsetof(Bars, pre_free));
  }
  __device__ __forceinline__ uint32_t pre_ready() const {
    return s + uint32_t(offsetof(Bars, pre_ready));
  }
  __device__ __forceinline__ uint32_t pre_ready2() const {
    return s + uint32_t(offsetof(Bars, pre_ready2));
  }
};
// The PROJ phase's scale preload (ia_tp7m_proj.cuh projw): at most kPreMaxPages pages per unit
// pass, kPageSfBytesU bytes of weight scale rows ([row 128][8 B]) per page.
constexpr int kPreMaxPages = 8;
constexpr uint32_t kPageSfBytesU = kPageBytes - kPageCodes; // 1,024
__device__ __forceinline__ BarAddrs bar_addrs(const Bars *b) { return BarAddrs{smem_u32(b)}; }

// The MMA N of a pass of ntok tokens (a multiple of 16, at least 16).
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 15) & ~15; }
// ---- B stage geometry: B item b in stage b mod 3 (the ring slot of the same page), stages 0, 1 at
//   the B stage base + st x kBStageBytes, stage 2 at kBStage2Off (codes, then the scale rows at +
//   kPageSfOff) ----
struct BGeo {
  static constexpr uint32_t kStages = uint32_t(kBStages);
  __device__ static __forceinline__ uint32_t stage_of(uint32_t bitem) { return bitem % kStages; }
  __device__ static __forceinline__ uint32_t use_of(uint32_t bitem) { return bitem / kStages; }
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + (st < 2u ? st * kBStageBytes : kBStage2Off);
  }
  __device__ static __forceinline__ uint32_t sf(uint32_t b, uint32_t st) {
    return codes(b, st) + kPageSfOff;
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
// One thread (ptid 32): the B stage of page j of the pass (the stage is free once its previous
// page's MMAs completed: the MMA commit on mma[stage]). The caller has made the image rows visible
// to the async proxy (operand_fence after its acquire of the image's counter). with_sf = false (the
// layer kernel's OPROJ units: their MMAs take the SFB banks from the OPROJ scale preload): the
// stage's codes only. half (the half last page: OPROJ's last page when its active K32 steps are the
// first four at most): K block 0 of the codes only (the MMAs of that page read no other byte of the
// stage's codes), the scales whole.
__device__ __forceinline__ void issue_b(const BarAddrs &bars, uint32_t bstage_s, UnitBState &bs,
                                        const BImage &img, int j, bool with_sf = true,
                                        bool half = false, uint32_t ring_full_s = 0u) {
  using G = BGeo;
  const uint32_t stage = G::stage_of(bs.bitem), use = G::use_of(bs.bitem);
  // B item b and ring item b are the same page in every unit phase (both counts advance by the
  // pages of each pass from 0), so stage b mod 3 is that page's ring slot and the stage's previous
  // page the slot's: the stage is free once that page's MMAs completed, i.e. the slot's mma barrier
  mbar_wait(bars.mma(stage), (use & 1u) ^ 1u);
  // with ring_full_s: the stage's copies complete on the ring's full barrier of the same page
  // (stage == slot: B item == ring item), this lane's arrive.expect_tx its fourth arrival
  // (Producer::page_solo / page make the other three), so the MMA warp waits one barrier per page;
  // bfull otherwise
  static_assert(kBStages == int(kASlots), "the B stage of a page is its ring slot");
  const uint32_t full = ring_full_s != 0u ? ring_full_s + stage * 8u : bars.bfull(stage);
  const uint32_t dst = G::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  const uint32_t kblks = half ? 1u : 2u;
  mbar_arrive_expect_tx(full, rows * (kblks * 128u + (with_sf ? kBRowBytes - 256u : 0u)));
  const int page = img.kpage0 + j;
#pragma unroll
  for (int q = 0; q < 2; ++q)
    if (uint32_t(q) < kblks)
      bulk_g2s(dst + uint32_t(q) * kKblkBytes,
               img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
               rows * 128u, full);
  if (with_sf)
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
// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
  uint32_t pass; // passes on the accumulator barriers (consume_pass_sf_preload) completed so far by
                 // this CTA: the parity of acc_full / acc_free
  uint32_t ph;    // bit s: parity of the next mma phase of ring slot s (unit pages the slot has
                  // held, mod 2)
};
// One lane of a converged warp (elect.sync: the lowest active lane, the same lane on every call of
// a converged warp).
__device__ __forceinline__ bool unit_elect_one() {
  uint32_t pred;
  asm volatile("{\n\t.reg .pred P;\n\telect.sync _|P, 0xffffffff;\n\tselp.u32 %0, 1, 0, P;\n\t}"
               : "=r"(pred));
  return pred != 0u;
}
// One MMA from descriptor words (the K-major 128-byte-swizzle shared memory descriptor = lo | hi <<
// 32: lo = start address in 16-B units | LBO 1 << 16, hi = SBO 64 | version 1 << 14 | 128-B swizzle
// 2 << 29; a K step adds its offset >> 4 to lo: no carry leaves the 14-bit address field for shared
// addresses below 2^18).
__device__ __forceinline__ void mma_mx_w(uint32_t d, uint32_t alo, uint32_t blo, uint32_t idesc,
                                         uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  constexpr uint32_t kHi = (1024u >> 4) | (1u << 14) | (2u << 29);
  asm volatile(
      "{\n\t.reg .pred p;\n\t.reg .b64 da, db;\n\tmov.b64 da, {%1, %7};\n\tmov.b64 db, {%2, "
      "%7};\n\t"
      "setp.ne.b32 p, %6, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %3, [%4], [%5], p;\n\t}" ::
          "r"(d),
      "r"(alo), "r"(blo), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate), "r"(kHi)
      : "memory");
}
// The eight MMAs of one page from descriptor words (desc = lo | hi << 32 as mma_mx_w's), for a
// converged warp's elected lane: ring slot page_s, B stage stage_s, banks sfa / sfb; first = the
// first page of the accumulator chain at acc_off (its first MMA overwrites that accumulator: the
// pass's first page, and in the OPROJ whole-K units also page kWoHalfPages0, the first page of
// acc1); MMA N = nmma, accumulator at tmem + acc_off. nk: the page's leading K32 steps issued
// (kKSteps: all; fewer only for a page whose later K32 blocks are zero codes in an operand, so that
// their products, and the skipped MMAs' contributions, are zero). A whole page (nk = kKSteps: 8 K32
// steps) is one asm block
// (mma_mx_page8_w): one 64-bit descriptor register per operand stepped in place (+ 2 per K32 step
// inside a K block, + the K block pitch - 6 at the block step; the lo word's 14-bit start field
// never carries out: shared addresses below 2^18), the four instruction descriptors idesc_kn(k & 3,
// n) and the scale columns sfa / sfb (+ 4 for the second K block) -- the same 8 MMAs, operands and
// accumulate flags as the per-step loop (which a page with fewer active steps runs).
__device__ __forceinline__ void mma_mx_page8_w(uint32_t d, uint32_t alo, uint32_t blo, uint32_t i0,
                                               uint32_t i1, uint32_t i2, uint32_t i3, uint32_t sfa,
                                               uint32_t sfb, uint32_t acc0, uint32_t a_kb16,
                                               uint32_t b_kb16) {
  constexpr uint32_t kHi = (1024u >> 4) | (1u << 14) | (2u << 29);
  asm volatile(
      "{\n\t.reg .pred p;\n\t.reg .b64 da, db;\n\t.reg .b32 sa, sb;\n\t"
      "mov.b64 da, {%1, %13};\n\tmov.b64 db, {%2, %13};\n\tsetp.ne.b32 p, %9, 0;\n\t"
      "add.u32 sa, %7, 4;\n\tadd.u32 sb, %8, 4;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %3, [%7], [%8], p;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %4, [%7], [%8], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %5, [%7], [%8], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %6, [%7], [%8], 1;\n\t"
      "add.s64 da, da, %10;\n\tadd.s64 db, db, %11;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %3, [sa], [sb], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %4, [sa], [sb], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %5, [sa], [sb], 1;\n\t"
      "add.s64 da, da, 2;\n\tadd.s64 db, db, 2;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], da, db, %6, [sa], [sb], 1;\n\t}" ::
          "r"(d),
      "r"(alo), "r"(blo), "r"(i0), "r"(i1), "r"(i2), "r"(i3), "r"(sfa), "r"(sfb), "r"(acc0),
      "l"(uint64_t(a_kb16 - 6u)), "l"(uint64_t(b_kb16 - 6u)), "r"(0u), "r"(kHi)
      : "memory");
}
__device__ __forceinline__ void issue_page_w(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                             uint32_t sfa, uint32_t sfb, bool first,
                                             int nmma = kNPass, uint32_t acc_off = kTmemAcc,
                                             int nk = kKSteps) {
  const uint32_t acc = tmem + acc_off;
  const uint32_t alo = ((page_s & 0x3FFFFu) >> 4) | (1u << 16),
                 blo = ((stage_s & 0x3FFFFu) >> 4) | (1u << 16);
  static_assert(kKSteps == 8 && (kKblkBytes >> 4) >= 6u,
                "one asm block per page: two K blocks of four K32 steps (32 B each)");
  if (nk == kKSteps) {
    mma_mx_page8_w(acc, alo, blo, idesc_kn(0, nmma), idesc_kn(1, nmma), idesc_kn(2, nmma),
                   idesc_kn(3, nmma), sfa, sfb, uint32_t(!first), kKblkBytes >> 4, kKblkBytes >> 4);
    return;
  }
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    if (k < nk)
      mma_mx_w(acc, alo + (kstep_off(k) >> 4), blo + (kstep_off(k) >> 4), idesc_kn(k, nmma),
               sfa + 4u * uint32_t(k >> 2), sfb + 4u * uint32_t(k >> 2), uint32_t(!first || k > 0));
}
// The end of a pass's epilogue on every consumer warp: the accumulator may be overwritten by the
// next pass.
__device__ __forceinline__ void pass_acc_release(const BarAddrs &bars, uint32_t accb, int lane) {
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(bars.acc_free(accb));
}
// The bf16 staging image of the staged epilogue (tp7m_oproj::consume_pass_sf_preload): token-major
// [64 tokens][128 rows] bf16 (16 KiB at staging_s, 16-B aligned), one 64-token group at a time
// (token tok0 + t of the group at staging_s + 256 t, row r at + 2 r).
constexpr uint32_t kStageGroup = unit_geom::kStagingTokens,
                   kStagingBytes = unit_geom::kStagingBytes; // 16,384
static_assert(kStageGroup == 64 && kStagingBytes == kStageGroup * uint32_t(kTile) * 2u,
              "bf16 staging [64][128]");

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
