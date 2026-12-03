#pragma once
// tcgen05 projection unit of the multi-request attention (PROJ and OPROJ share it): one unit
// multiplies a 128-row weight tile over a K range of whole 256-wide pages with the tokens of the
// call as the N dimension of the MMA: eight MMAs per page, M128 x N mma_n(ntok) x K32
// (tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale: E4M3 x E4M3 with one UE8M0 scale per row
// and K32 block), the unit's pages chained into one FP32 accumulator (8 K32 steps per page; the K
// partitions and chain lengths: ia_tp7m_proj.cuh, ia_tp7m_oproj.cuh); column n of the result
// depends on token n alone. A pass covers all N tokens (the wide pass of N = 136 / 144 below; the
// PROJ big pass of N > 144, ia_tp7m_proj.cuh) or one OPROJ token group of at most 128 tokens
// (oproj_opb, N > 144, ia_tp7m_oproj_phase.cuh).
//
// Operands (both K-major, 128-byte swizzle, one 16-B chunk index XOR (row & 7)), geometry in
// ia_unit_layout.h:
//   A = a weight page, one ring slot: codes [kblk 2][row 128][128 B] (32,768 B), then the UE8M0
//       scales [row 128][8 B] (byte k = K32 block k of the page), 33,792 B = kRingSlotBytes;
//   B = a page of the token image's K-block-major codes ([kblk][ncap][128 B]) staged in the op
//       scratch by one 1-D bulk copy of ntok rows per K block: the engine's two wide B stages
//       ([kblk 2][token kWRows = 144][128 B]) at op scratch [0, 73,728) ("wide passes" below; the
//       scale feed reads the image's token scales [page][ncap][8 B] from global memory); the PROJ
//       big pass and the OPROJ pipelines stage their own (ia_tp7m_proj.cuh,
//       ia_tp7m_oproj_phase.cuh).
// Tensor memory (columns of the CTA's 512-column allocation): the accumulator [0, mma_n(ntok))
// (lane = weight row, column = token), four SFA banks [256, 288) (8 columns per ring slot), the SFB
// banks from column 288 (8 columns per B stage of a pass of at most 128 tokens; the wide passes'
// merged 16-column banks, sfbm_col). A bank holds, for the page's two groups of four K32 blocks,
// the four-column scale layout of the MMA (column c of a group = the scale words of rows 32 c .. 32
// c + 31, the same words in every lane quarter; the MMA's scale-factor ids select the byte = the
// K32 block inside the group). The MMA's sub-partition q (rows 32 q .. 32 q + 31) reads its SFA
// from lane quarter q, column q, and the SFB of token group g (tokens 32 g .. 32 g + 31) from lane
// quarter q, column g, so every quarter holds every SFB column and its own SFA column; the full
// copy in every quarter is the superset that serves both.
//
// Roles of the engine's pass, the wide PROJ pass (consumer warps 0..7, producer warps 8..11 = ptid
// 0..127):
//   producer, all four warps: the A pages through the ring in page order (one arrival per warp;
//     ring_page_commit: a slot is refilled once the MMA commit of its previous page completed; the
//     pages issued during NORM by Producer::page); producer warp 9 also fills the B stages: both
//     stages after the gate, then B_{j + 2} once page j + prefetched entered the ring, a K block
//     once the MMA commit of its previous K block completed (produce_pass_w, issue_b_w);
//   consumer warps 0..3: the scale factors of each page from global memory into the banks, at most
//     the ring depth ahead of the MMAs (a bank is rewritten only after the MMAs of its previous
//     page retired; FeedSrc);
//   consumer warp kMmaWarpW = 6, all 32 lanes converged, one elected lane issues: the MMAs (four
//     per K block, after the K block's copy landed) and the commits (one per K block on its B
//     sub-stage's free barrier, mma[slot] per page, acc_full at the pass end); all eight consumer
//     warps: the epilogue of the pass (tcgen05.ld of 32-token column chunks into registers, the
//     caller's callback per (row, chunk)), then acc_free.
//   A warp that executes the .sync.aligned tcgen05 instructions (scale stores, epilogue loads)
//     never holds a single-thread loop at the same time: the MMA warp runs its issue loop
//     converged to the end before it joins the epilogue.
//
// Barrier phases are derived from counters, never assumed: the A ring from the ring item index
// (Consumer / Producer), the B stages from the CTA's B item count (UnitBState / UnitCState::bitem),
// mma / sfa per ring slot from the count of unit pages the slot has held (UnitCState::ph, one
// parity bit per slot: the ring also carries pages that are not unit pages), the accumulator
// barriers from the pass count.
//
// Epilogues: consume_pass_w (register callback), and the pair epilogues of the OPROJ K halves
// (staged_epilogue_pair_pre / _post / _hi: the other K half's FP32 partial added in FP32, bf16
// staging and a record callback).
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
  uint64_t
      sfa[kRingSlots];    // count 4: lane 0 of consumer warps 0..3, the slot's SFA bank is written
  uint64_t sfb[kBStages]; // count 4: the same warps, the stage's SFB bank is written
  uint64_t mma[kRingSlots]; // count 1: tcgen05.commit of the page's eight MMAs
  uint64_t acc_full[2];     // count 1: tcgen05.commit of the pass's MMAs
  uint64_t acc_free[2];     // count 8: lane 0 of every consumer warp after its epilogue loads
};
constexpr int kBarCount = int(sizeof(Bars) / 8);
static_assert(kBarCount == 14, "unit mbarriers: sfa[4] sfb[2] mma[4] acc_full[2] acc_free[2]");
// The wide pass's B sub-stages (the wide PROJ pass, N = 136 / 144): K block q of B stage st is
// sub-stage 2 st + q with its own full barrier (count 1 + tx: the K block's copy) and free barrier
// (count 1: the tcgen05.commit after the K block's four MMAs), so each K block is refilled once its
// own MMAs completed; every parity from the B item count (use = bitem / 2). Initialized by
// init_wide_bsub (the wide calls' NORM-time PROJ prefetch, producer thread 0, before the NORM ->
// PROJ CTA barrier that separates the initialization from every use); static shared memory, never
// repurposed.
__shared__ __align__(8) uint64_t g_wide_bsub_full[2 * kBStages];
__shared__ __align__(8) uint64_t g_wide_bsub_free[2 * kBStages];
// One thread; the caller fences the initialization (mbar_fence_init).
__device__ __forceinline__ void init_wide_bsub() {
#pragma unroll
  for (int i = 0; i < 2 * kBStages; ++i) {
    mbar_init(smem_u32(&g_wide_bsub_full[i]), 1u);
    mbar_init(smem_u32(&g_wide_bsub_free[i]), 1u);
  }
}
// One thread; the caller fences the initialization (mbar_fence_init) with its other barriers.
__device__ __forceinline__ void init_bars(Bars *b) {
  const uint32_t s = smem_u32(b);
#pragma unroll
  for (int i = 0; i < kBStages; ++i) {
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

// The MMA N of a pass of ntok tokens (a multiple of 16, at least 16).
__host__ __device__ constexpr int mma_n(int ntok) { return ntok <= 16 ? 16 : (ntok + 15) & ~15; }

// ---- the token image of a pass ----
struct BImage {
  const uint8_t *codes; // [kblk][ncap][128 B], 16-B chunk c of token t at chunk c ^ (t & 7)
  const uint8_t *sf;    // [page][ncap][8 B]
  int ncap;             // token capacity of the image (row pitch of a K block)
  int kpage0;           // image page of the unit's first page
  int tok0, ntok; // the pass's tokens: tok0 a multiple of 8 (the swizzle phase of the stage rows =
                  // the image's), ntok a multiple of 8, <= kWRows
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
// The image was stored by other CTAs through the generic proxy and gated by a counter the caller
// polled: order the bulk copies behind the acquire.
__device__ __forceinline__ void operand_fence() {
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// ---- consumer side ----
struct UnitCState {
  uint32_t bitem; // B stages consumed so far by this CTA
  uint32_t pass;  // passes on the accumulator barriers (pass_mainloop_w) completed so far by this
                  // CTA: the parity of acc_full / acc_free
  uint32_t ph; // bit s: parity of the next mma / sfa phase of ring slot s (unit pages the slot has
               // held, mod 2)
};
// One block-scaled MMA from a converged warp (a pass's MMA warp; every lane, the same operands):
// elect.sync picks the lane that issues it (one MMA per warp), without ptxas's per-thread issue
// loop of a single-lane branch.
__device__ __forceinline__ void mma_mx_w(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                         uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{\n\t.reg .pred p, e;\n\tsetp.ne.b32 p, %6, 0;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], "
               "[%5], p;\n\t}" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
// The eight MMAs of one page from the converged MMA warp (one elected lane issues each): A slot
// page_s, B stage stage_s, banks sfa / sfb, MMA N = nmma; first = the pass's first page (its first
// MMA overwrites the accumulator). Used by the opb passes (ia_tp7m_oproj_phase.cuh oproj_opb).
__device__ __forceinline__ void issue_page(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                           uint32_t sfa, uint32_t sfb, bool first, int nmma) {
  const uint32_t acc = tmem + kTmemAcc;
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    mma_mx_w(acc, desc_sw128(page_s + kstep_off(k)), desc_sw128(stage_s + kstep_off(k)),
             idesc_kn(k, nmma), sfa + 4u * uint32_t(k >> 2), sfb + 4u * uint32_t(k >> 2),
             uint32_t(!first || k > 0));
}
// The scale feed's global sources of one pass (pass_mainloop_w): row scales of page j at a_sf + j
// kPageBytes (the unit's weight pages: layer constants, __ldg), token scales of page j at b_sf + j
// b_pitch, token t of the pass at + 8 t (the image's scale region from the pass's first token:
// other CTAs' generic stores of this call, so every feed lane first acquires the pass's gate words
// gw[i] >= gt[i] itself, the producer's B gate words and targets, then reads them at L2 by
// __ldcg). The feed loads page j + 1's scales while it stores page j's banks, so a bank store
// waits only for its bank (the slot's / stage's previous page retired), not for the copies. The
// feed reads no byte of a ring slot or a B stage, so the MMAs are their only readers and the
// producers refill them on the MMA commits (produce_pass_w).
struct FeedSrc {
  const uint8_t *a_sf = nullptr;
  const uint8_t *b_sf = nullptr;
  size_t b_pitch = 0;
  const uint32_t *gw[2] = {nullptr, nullptr};
  uint32_t gt[2] = {0u, 0u};
};
__device__ __forceinline__ void feed_acquire(const FeedSrc &fs) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
    if (fs.gw[i] != nullptr)
      while (!counter_reached(ld_acquire_gpu(fs.gw[i]), fs.gt[i]))
        __nanosleep(32);
}
// The end of a pass's epilogue on every consumer warp: the accumulator may be overwritten by the
// next pass.
__device__ __forceinline__ void pass_acc_release(const BarAddrs &bars, uint32_t accb, int lane) {
  tc_fence_before();
  __syncwarp();
  if (lane == 0)
    mbar_arrive(bars.acc_free(accb));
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
  for (int i = 0; i < 32;
       i += 2) { // one cvt.rn.bf16x2.f32 per token pair (the bits of two f32_to_bf16_bits)
    const uint32_t p = pack_bf16x2(v[i], v[i + 1]);
    if (tok0 + i < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(p & 0xffffu))
                   : "memory");
    if (tok0 + i + 1 < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i + 1) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(p >> 16))
                   : "memory");
  }
}
// The same stores at staging token rel0 = tok0 - the staging group's first token (groups that start
// at any multiple of 32: the wide split's kh = 1 side, staged_epilogue_pair_hi).
__device__ __forceinline__ void stage_bf16_rel(uint32_t staging_s, int rel0, int tok0, int ntok,
                                               int row, const float (&v)[32]) {
  const uint32_t dst = staging_s + uint32_t(rel0) * (uint32_t(kTile) * 2u) + uint32_t(row) * 2u;
#pragma unroll
  for (int i = 0; i < 32; i += 2) { // one cvt.rn.bf16x2.f32 per token pair (the same bits)
    const uint32_t p = pack_bf16x2(v[i], v[i + 1]);
    if (tok0 + i < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(p & 0xffffu))
                   : "memory");
    if (tok0 + i + 1 < ntok)
      asm volatile("st.shared.b16 [%0], %1;" ::"r"(dst + uint32_t(i + 1) * (uint32_t(kTile) * 2u)),
                   "h"(uint16_t(p >> 16))
                   : "memory");
  }
}

// ---- wide passes: one pass over 129 .. kWRows tokens ----
// A call of kNPass < N <= kWRows tokens (N = 136 / 144) runs every unit as ONE pass over all its
// tokens: each weight page enters the ring once and feeds ONE MMA per K32 step over all the pass's
// tokens (M128 x N mma_n(N), accumulator columns [0, mma_n(N)), accumulator column = token index;
// issue_page_w below); column n depends on token n alone. Geometry: two wide B stages of kWRows
// token rows' codes ([kblk 2][row 144][128 B], each K block 1 KiB aligned for the 128-B swizzle;
// the scale feed reads the token scales from global memory) at op scratch [0, 73,728) (stage pitch
// 36,864); the B scale factors of a stage
// in one merged 16-column SFB bank (sfbm_col below, TMEM [288, 320)). The B stage barriers, counts
// and parities are those of the unit engine's B stages (two stages, one B item per page:
// UnitBState / UnitCState).
constexpr int kWRows = 144;
constexpr uint32_t kWKblkPitch = uint32_t(kWRows) * 128u;                 // 18,432
constexpr uint32_t kWStageBytes = 2u * kWKblkPitch;                       // 36,864: codes only
constexpr uint32_t kWStagePitch = (kWStageBytes + 1023u) & ~1023u;        // 36,864
constexpr uint32_t kWStageEnd = kBStageOff + kWStagePitch + kWStageBytes; // 73,728
constexpr uint32_t kWStagingOff = kBStageOff + 2u * kWStagePitch; // 73,728: bf16 staging [64][128]
constexpr uint32_t kWBlock1Off = uint32_t(kNPass) * 128u;         // block 1 rows inside a K block
constexpr uint32_t kTmemSfbW = unit_geom::kTmemEnd;               // [304, 320)
// One MMA per K32 step over all the pass's tokens (N = mma_n(ntok) <= 256) instead of one per
// 128-token block: the B scale factors of a stage in one 16-column bank, token n at column n / 32,
// lane n % 32 (the layout of the 128-token banks continued past column 3), K32 blocks 0..3 at
// columns [0, 8), blocks 4..7 at [8, 16); the bank of stage st at [kTmemSfb + 16 st, + 16) = [288,
// 320), the columns of the 128-token SFB banks and the block-1 banks.
constexpr uint32_t kSfbMBank = 16;
__device__ __forceinline__ uint32_t sfbm_col(uint32_t stage) {
  return kTmemSfb + stage * kSfbMBank;
}
static_assert(kTmemSfb + 2u * kSfbMBank <= kTcTmemCols &&
                  kTmemSfb + 2u * kSfbMBank == kTmemSfbW + 2u * kTmemSfBank,
              "the merged SFB banks cover the classic and block-1 SFB banks");
static_assert(kBRowBytes == 256u + 8u && kWKblkPitch % 1024u == 0u && kWStagePitch % 1024u == 0u &&
                  kWBlock1Off % 1024u == 0u && kWStageEnd <= kWStagingOff &&
                  kWStagingOff % 16u == 0u &&
                  kTmemSfbW + uint32_t(kBStages) * kTmemSfBank <= kTcTmemCols &&
                  kTmemAcc + uint32_t(kWRows) <= kTmemSfa && kWRows - kNPass <= 32,
              "wide B stages: 1 KiB aligned K blocks, the staging after the stages; block-1 SFB "
              "banks and the "
              "accumulator columns [0, kWRows) free; block 1 is one 32-token scale group");
__host__ __device__ constexpr bool wide_call(int n) { return n > kNPass && n <= kWRows; }
struct BGeoW {
  __device__ static __forceinline__ uint32_t codes(uint32_t b, uint32_t st) {
    return b + st * kWStagePitch;
  }
};
__device__ __forceinline__ uint32_t kstep_off_w(int k) {
  return uint32_t(k >> 2) * kWKblkPitch + uint32_t(k & 3) * 32u;
}
// The B warp (producer warp 9, every lane; one elected lane issues): the wide B stage of page j,
// the codes of all img.ntok <= kWRows rows of the image's columns, per K block q as sub-stage 2
// stage + q: its previous use (B item bitem - 2) released it by the commit after that page's K
// block q MMAs (g_wide_bsub_free, phase use - 1), then its copy on its own full barrier
// (g_wide_bsub_full). The token scales are not copied (the scale feed reads them from global
// memory, FeedSrc).
__device__ __forceinline__ void issue_b_w(uint32_t bstage_s, UnitBState &bs, const BImage &img,
                                          int j) {
  const uint32_t stage = bs.bitem & 1u, use = bs.bitem >> 1;
  const uint32_t dst = BGeoW::codes(bstage_s, stage);
  const uint32_t rows = uint32_t(img.ntok);
  const int page = img.kpage0 + j;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const uint32_t sub = 2u * stage + uint32_t(q);
    if (bs.bitem >= 2u)
      mbar_wait(smem_u32(&g_wide_bsub_free[sub]), (use - 1u) & 1u);
    const uint32_t subfull = smem_u32(&g_wide_bsub_full[sub]);
    mbar_arrive_expect_tx_elect(subfull, rows * 128u);
    bulk_g2s_elect(dst + uint32_t(q) * kWKblkPitch,
                   img.codes + (size_t(2 * page + q) * size_t(img.ncap) + size_t(img.tok0)) * 128,
                   rows * 128u, subfull);
  }
  ++bs.bitem;
}
// All four producer warps, one wide pass: pages `prefetched` .. npages - 1 of the unit through the
// ring, producer warp 9 filling the wide B stages: both stages at once after gate() (the image's
// readiness and operand_fence), then B_{j + 2} right after page j + prefetched entered the ring
// (both wait for the MMAs of page j: the slot of page j + prefetched is freed by them when
// prefetched = kRingSlots, the B stage of page j + 2 by them always; a B fill never precedes the
// arrival on a page the MMAs it waits for depend on, so there is no cycle for any prefetched >= 0).
// Pages 0 .. prefetched - 1 were issued by the caller ahead of the pass; prefetched <= npages: the
// consumers take exactly npages ring items per pass, so a caller that issued more pages than the
// unit has desynchronizes the ring and hangs. A ring slot / B stage is refilled once the MMA commit
// of the page that last read it completed (mma(item % 4), completion item / 4 - 1 for the A slot of
// ring item `item`, ring_page_commit; issue_b_w for the stage), the CUTLASS UMMA consumer-release
// pattern. No role waits the ring's empty barriers past their first phase (the NORM-time
// prefetch's Producer::page waits ring empty for items 0..3: the fresh barriers' preceding phase,
// complete at once), and they get no arrival in the call (the wide PROJ pass is the ring's only
// user in the call; no later phase of this segment waits them; these static barriers are never
// invalidated, so the last pages' mma(slot) commits, which no role waits, land harmlessly). Ring
// items and B items are the pass's unit-engine pages in order.
__device__ __forceinline__ void ring_page_commit(Producer &prod, const BarAddrs &bars,
                                                 const void *src, uint32_t bytes) {
  if (prod.item >= uint32_t(kRingSlots))
    mbar_wait(bars.mma(prod.item & (kRingSlots - 1)), ((prod.item >> 2) - 1u) & 1u);
  prod.page_nowait(src, bytes);
}
template <class Gate>
__device__ __forceinline__ void produce_pass_w(Producer &prod, UnitBState &bs, const BarAddrs &bars,
                                               uint32_t bstage_s, const uint8_t *pages, int npages,
                                               int prefetched, const BImage &img, Gate &&gate) {
  constexpr int kAhead = int(kBStages);
  const bool b_lane =
      (prod.ptid >> 5) == 1; // the B warp: producer warp 9, every lane (issue_b_w elects)
  if (b_lane) {
    gate();
#pragma unroll
    for (int i = 0; i < kAhead; ++i)
      if (i < npages)
        issue_b_w(bstage_s, bs, img, i);
  }
#pragma unroll 1
  for (int j = 0; j < npages; ++j) {
    if (j + prefetched < npages)
      ring_page_commit(prod, bars, pages + size_t(j + prefetched) * kPageBytes, kPageBytes);
    if (b_lane && j + kAhead < npages)
      issue_b_w(bstage_s, bs, img, j + kAhead);
  }
  if (!b_lane)
    bs.bitem += uint32_t(npages);
}
// The eight MMAs of one page of a wide pass: one MMA per K32 step over all the pass's tokens (N =
// nmma = mma_n(ntok) <= kWRows, accumulator column = token), the stage's merged SFB bank sfbm
// (kSfbMBank). Issued by a converged MMA warp (oproj_opb_w, ia_tp7m_oproj_phase.cuh): one elected
// lane per MMA (mma_mx_w).
constexpr int kMmaWarpW = 6;
static_assert(kMmaWarpW >= 4 && kMmaWarpW < 8,
              "the wide pass's MMA warp: a consumer warp past the feed warps");
// K block q of a page (K32 steps 4 q .. 4 q + 3): the same MMAs as issue_page_w's, for the B
// sub-stages
__device__ __forceinline__ void issue_kblk_w(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                             uint32_t sfa, uint32_t sfbm, bool first, int nmma,
                                             int q) {
  const uint32_t acc0 = tmem + kTmemAcc;
#pragma unroll
  for (int k = 4 * q; k < 4 * q + 4; ++k)
    mma_mx_w(acc0, desc_sw128(page_s + kstep_off(k)), desc_sw128(stage_s + kstep_off_w(k)),
             idesc_kn(k, nmma), sfa + 4u * uint32_t(k >> 2), sfbm + 8u * uint32_t(k >> 2),
             uint32_t(!first || k > 0));
}
__device__ __forceinline__ void issue_page_w(uint32_t tmem, uint32_t page_s, uint32_t stage_s,
                                             uint32_t sfa, uint32_t sfbm, bool first, int nmma) {
  const uint32_t acc0 = tmem + kTmemAcc;
#pragma unroll
  for (int k = 0; k < kKSteps; ++k)
    mma_mx_w(acc0, desc_sw128(page_s + kstep_off(k)), desc_sw128(stage_s + kstep_off_w(k)),
             idesc_kn(k, nmma), sfa + 4u * uint32_t(k >> 2), sfbm + 8u * uint32_t(k >> 2),
             uint32_t(!first || k > 0));
}
// All 256 consumer threads: the main loop of one wide pass of a unit of npages pages over ntok
// tokens (scale feed, MMAs), then the wait for the pass's accumulator; the state is advanced to the
// pass end (the caller runs the epilogue and arrives acc_free). Returns the accumulator barrier
// index of the pass. The scale feed (fs: global memory) writes the stage's merged SFB bank
// (sfbm_col: tokens 0..127 at columns 0..3 / 8..11, tokens 128 + lane at columns 4 / 12, lanes past
// the pass's tokens zero), the converged MMA warp (kMmaWarpW = 6) runs issue_kblk_w per K block of
// the B sub-stages (g_wide_bsub_*; one elected lane issues each MMA and commit).
__device__ __forceinline__ uint32_t pass_mainloop_w(Consumer &cons, UnitCState &cs,
                                                    const BarAddrs &bars, uint32_t bstage_s,
                                                    uint32_t tmem, int npages, int ntok, int lane,
                                                    int warp, const FeedSrc &fs) {
  const uint32_t item0 = cons.item, bitem0 = cs.bitem;
  uint32_t ph = cs.ph;
  const uint32_t pass = cs.pass, accb = pass & 1u, acc_par = (pass >> 1) & 1u;
  if (warp < 4) {
    // scale factors from global memory, one page ahead (FeedSrc), the block-1 tokens 128 + lane too
    const uint32_t quarter = uint32_t(warp * 32) << 16;
    const int n1g = ntok - kNPass;
    feed_acquire(fs);
    uint2 pa[4], pb[4], pc;
    const auto feed_load = [&](int j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        pa[c] = __ldg(reinterpret_cast<const uint2 *>(fs.a_sf + size_t(j) * kPageBytes +
                                                      size_t(32 * c + lane) * 8u));
        pb[c] = __ldcg(reinterpret_cast<const uint2 *>(fs.b_sf + size_t(j) * fs.b_pitch +
                                                       size_t(32 * c + lane) * 8u));
      }
      pc = lane < n1g ? __ldcg(reinterpret_cast<const uint2 *>(fs.b_sf + size_t(j) * fs.b_pitch +
                                                               size_t(kNPass + lane) * 8u))
                      : make_uint2(0u, 0u);
    };
    feed_load(0);
#pragma unroll 1
    for (int j = 0; j < npages; ++j) {
      const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
      const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & 1u;
      const uint32_t par = (ph >> slot) & 1u;
      uint32_t va[8], vb[8], vc[8];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        va[c] = pa[c].x;
        va[4 + c] = pa[c].y;
        vb[c] = pb[c].x;
        vb[4 + c] = pb[c].y;
        vc[c] = 0u;
        vc[4 + c] = 0u;
      }
      vc[0] = pc.x;
      vc[4] = pc.y;
      if (j + 1 < npages)
        feed_load(j + 1);
      tc_bar_wait(bars.mma(slot), par ^ 1u); // the slot's previous page retired its bank
      // the stage's previous page (item - 2) retired its SFB banks: its MMA commit on
      // mma((item - 2) % 4); mma's next phase there needs page item + 2, fed after this page, so
      // the phase is never overtaken
      if (item >= 2u)
        tc_bar_wait(bars.mma((item - 2u) & (kRingSlots - 1)), ((item - 2u) >> 2) & 1u);
      tc_fence_after();
      tmem_st_x8(tmem + quarter + kTmemSfa + slot * kTmemSfBank, va);
      { // the merged SFB bank: tokens 0..127 at columns 0..3 (K blocks 0..3) / 8..11 (4..7), 128..
        // at 4 / 12
        const uint32_t wb[16] = {vb[0], vb[1], vb[2], vb[3], vc[0], 0u, 0u, 0u,
                                 vb[4], vb[5], vb[6], vb[7], vc[4], 0u, 0u, 0u};
        tmem_st_x16u(tmem + quarter + sfbm_col(stage), wb);
      }
      tc_st_wait();
      tc_fence_before();
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(bars.sfa(slot));
        mbar_arrive(bars.sfb(stage));
      }
      ph ^= 1u << slot;
    }
  } else if (warp == kMmaWarpW) {
    { // all 32 lanes of the MMA warp (consumer warp 6, SM sub-partition 2), converged: each MMA /
      // commit issued once by an elected lane
      if (pass > 0u)
        mbar_wait(bars.acc_free((pass - 1u) & 1u), ((pass - 1u) >> 1) & 1u);
      tc_fence_after();
      const int nmw = mma_n(ntok); // one MMA per K32 step over every token of the pass
#pragma unroll 1
      for (int j = 0; j < npages; ++j) {
        const uint32_t item = item0 + uint32_t(j), slot = item & (kRingSlots - 1);
        const uint32_t bitem = bitem0 + uint32_t(j), stage = bitem & 1u, use = bitem >> 1;
        mbar_wait(cons.ring.full_s + slot * 8u, (item >> 2) & 1u);
        mbar_wait(bars.sfa(slot), (ph >> slot) & 1u);
        // the B sub-stages: each K block's four MMAs after its own copy landed, then its free
        // commit
        mbar_wait(bars.sfb(stage), use & 1u);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const uint32_t sub = 2u * stage + uint32_t(q);
          mbar_wait(smem_u32(&g_wide_bsub_full[sub]), use & 1u);
          tc_fence_after();
          issue_kblk_w(tmem, cons.ring.ring_s + slot * kRingSlotBytes,
                       BGeoW::codes(bstage_s, stage), tmem + kTmemSfa + slot * kTmemSfBank,
                       tmem + sfbm_col(stage), j == 0, nmw, q);
          tc_commit_elect(smem_u32(&g_wide_bsub_free[sub]));
        }
        tc_commit_elect(bars.mma(slot));
        ph ^= 1u << slot;
      }
      tc_commit_elect(bars.acc_full(accb));
    }
    __syncwarp();
  }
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
// All 256 consumer threads, one wide pass with the register epilogue: epi(row, tok0, n, v) per
// (weight row, 32-token chunk k) with the chunk's n <= 32 result columns v[0 .. n) (warp w: rows 32
// (w & 3) + lane, chunks k = w >> 2, + 2, ...; accumulator column = token). cons.item and the state
// advance by the pass.
template <class Epi>
__device__ __forceinline__ void consume_pass_w(Consumer &cons, UnitCState &cs, const BarAddrs &bars,
                                               uint32_t bstage_s, uint32_t tmem, int npages,
                                               int ntok, Epi &&epi, int lane, int warp,
                                               const FeedSrc &fs) {
  const uint32_t accb =
      pass_mainloop_w(cons, cs, bars, bstage_s, tmem, npages, ntok, lane, warp, fs);
  const uint32_t acc_s = tmem + (uint32_t(warp & 3) * 32u << 16) + kTmemAcc;
  const int row = 32 * (warp & 3) + lane;
  // the warp's chunks two at a time (one tcgen05.wait::ld per pair), then their stores: the same
  // values
#pragma unroll 1
  for (int tok0 = 32 * (warp >> 2); tok0 < ntok; tok0 += 128) { // warp-uniform
    const int tok1 = tok0 + 64;
    float v0[32], v1[32];
    tmem_ld_x32(acc_s + uint32_t(tok0), v0);
    if (tok1 < ntok)
      tmem_ld_x32(acc_s + uint32_t(tok1), v1);
    tc_ld_wait();
    epi(row, tok0, min(32, ntok - tok0), v0);
    if (tok1 < ntok)
      epi(row, tok1, min(32, ntok - tok1), v1);
  }
  pass_acc_release(bars, accb, lane);
}
// The staged epilogue of an OPROJ K-half-0 pass (ia_tp7m_oproj_phase.cuh oproj_opb, oproj_opb_w)
// with the K-half-1 FP32 partial loads one 64-token group ahead: the partial of (token t, row) at
// slice[t pitch + row] (the kh = 1 unit's EpiStoreF32 into the pair buffer); wait() (every lane's
// acquire of the tile's pair tag), then the thread's chunk of group 0 is loaded; per group the
// accumulator chunk is read, the loaded partial is added (v = RN(v + p): the FP32 accumulator value
// plus the FP32 partial), the next group's chunk loads are issued into the same registers (pn: one
// chunk of partials live, the loads in flight over the staging, barriers and records), the bf16
// values staged (the sum's one rounding), the consumer barrier, rec and a second barrier (the
// consumed panel lines are not discarded: the slot's panel region also holds other instances'
// tag- and flag-polled records, which a discard could leave undefined for their later calls). Two
// parts: staged_epilogue_pair_pre waits the partner's release (wait())
// and loads the warp's first 32-token chunk of the partials (pn, the chunk tokens 32 (warp >> 2)
// ..); staged_epilogue_pair_post runs the rest from there (the accumulator reads, the adds,
// staging and records). A caller may run _pre before its acc_full wait, so the pair wait
// and the first chunk's L2 round trip overlap the unit's last MMAs.
template <class Wait>
__device__ __forceinline__ void staged_epilogue_pair_pre(int row, int ntok, Wait &&wait,
                                                         const float *slice, int pitch, int warp,
                                                         float (&pn)[32]) {
  wait();
  const int c0 = 32 * (warp >> 2);
  if (c0 < ntok) {
    const int n = min(32, ntok - c0);
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (i < n)
        pn[i] = __ldcg(slice + size_t(c0 + i) * size_t(pitch) + size_t(row));
  }
}
template <class Rec>
__device__ __forceinline__ void
staged_epilogue_pair_post(uint32_t acc_s, int row, int ntok, uint32_t staging_s, const float *slice,
                          int pitch, Rec &&rec, int tid, int warp, float (&pn)[32]) {
  const int c0 = 32 * (warp >> 2);
#pragma unroll 1
  for (int g = 0; g * int(kStageGroup) < ntok; ++g) {
    const int tok0 = g * int(kStageGroup) + c0;
    if (tok0 < ntok) { // warp-uniform
      float v[32];
      tmem_ld_x32(acc_s + uint32_t(tok0), v);
      tc_ld_wait();
      const int n = min(32, ntok - tok0);
#pragma unroll
      for (int i = 0; i < 32; ++i)
        if (i < n)
          v[i] = __fadd_rn(v[i], pn[i]);
      const int tn = tok0 + int(kStageGroup);
      if (tn < ntok) { // the next group's chunk (warp-uniform), once pn's values are added
        const int nn = min(32, ntok - tn);
#pragma unroll
        for (int i = 0; i < 32; ++i)
          if (i < nn)
            pn[i] = __ldcg(slice + size_t(tn + i) * size_t(pitch) + size_t(row));
      }
      stage_bf16_chunk(staging_s, g, tok0, ntok, row, v);
    }
    consumer_sync();
    rec(g * int(kStageGroup), min(int(kStageGroup), ntok - g * int(kStageGroup)), staging_s, tid);
    consumer_sync();
  }
}
// The wide pair's split epilogue, kh = 1 side (ia_tp7m_oproj_phase.cuh oproj_opb_w): tokens t0 ..
// ntok - 1 (t0 a multiple of 32; 64-token staging groups from t0, each staged from its staging
// token 0) of a K-half-1 unit whose K-half-0 partner stored its FP32 accumulator at fslice[token
// pitch + row] (the caller waited the partner's release first). v = RN(that FP32 value + this
// unit's FP32 accumulator): the IEEE sum the K-half-0 unit forms in its staged epilogue (its own
// FP32 accumulator + the K-half-1 FP32 partial; the add is commutative), so every staged value,
// record and output follows the same formula; then the consumer barrier, rec and barrier per group
// (the hand-off lines are not discarded, as in staged_epilogue_pair_post).
template <class Rec>
__device__ __forceinline__ void staged_epilogue_pair_hi(uint32_t acc_s, int row, int t0, int ntok,
                                                        uint32_t staging_s, const float *fslice,
                                                        int pitch, Rec &&rec, int tid, int warp) {
  const int c0 = 32 * (warp >> 2);
#pragma unroll 1
  for (int gt0 = t0; gt0 < ntok; gt0 += int(kStageGroup)) {
    const int tok0 = gt0 + c0;
    if (tok0 < ntok) { // warp-uniform
      float v[32], p[32];
      tmem_ld_x32(acc_s + uint32_t(tok0), v);
      const int n = min(32, ntok - tok0);
#pragma unroll
      for (int i = 0; i < 32; ++i)
        p[i] = i < n ? __ldcg(fslice + size_t(tok0 + i) * size_t(pitch) + size_t(row)) : 0.f;
      tc_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; ++i)
        if (i < n)
          v[i] = __fadd_rn(p[i], v[i]);
      stage_bf16_rel(staging_s, c0, tok0, ntok, row, v); // staging token tok0 - gt0 = c0
    }
    consumer_sync();
    rec(gt0, min(int(kStageGroup), ntok - gt0), staging_s, tid);
    consumer_sync();
  }
}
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
