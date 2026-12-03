#pragma once
#include "ia_m3_collective.cuh"
#include "ia_m3_mma.cuh"
#include "ia_m3_proj.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace attn {

// DCP8 role table (148 CTAs, in phase order): NORM 0..15 (8 tokens x 2 slices; the lowest CTA ids
// take the SMs the predecessor MoE releases first); PROJ 0..135 = (head cta / 8, pair cta % 8), 17
// heads x 8 tile pairs, the pair's 7 K-page items on one CTA; QKFIN 80..113 (TP8: 46..79; two
// CTAs per head);
// ATTN items round-robin over CTAs 0..135; COMBINE 0..127 (token x own head, token t on CTAs
// 16 ((t + 7) % 8) .. + 15: the helpers 112..127 take token 0); OPROJ main 0..111 + helpers
// 112..147; OWNER 0..55 (two (token, chunk) tasks per CTA). CTAs 136..147 form the index queue of
// the next layer and only help OPROJ here.
constexpr int kQkHeads = kMaxHeads + 1; // 16 query heads + the K head
constexpr int kQkPairs = 8;             // 16-row tile pairs per head
constexpr int kProjCtas = kQkHeads * kQkPairs;
constexpr int kAttnItemCtas = kProjCtas;
constexpr int kNormBase = 0;
// TP8: the QKFIN CTAs are early-dispatched index-NORM CTAs (46..79), far below the late PROJ CTAs
// (kProjLateCta0..: the last dispatched, whose PROJ ends last): no CTA dispatched close to the
// attention NORM's completion runs a QKFIN warm pass ahead of its packed xq pages and PROJ, and the
// QKFIN of every head waits idle for its partials on a CTA that landed early; the index NORM those
// CTAs run first precedes the attention NORM.
constexpr int kQkfinBase = kHeadParallelAttention ? 46 : 80;
constexpr int kIdxQueueBase = kProjCtas;
static_assert(kProjCtas == 136 && kNormBase + kQ * proj::kNormAttnSlices <= kProjCtas &&
                  kQkfinBase + 2 * kQkHeads <= kProjCtas && kQ * kMaxHeads <= kProjCtas,
              "DCP8 role table: NORM, QKFIN and COMBINE CTAs lie inside the PROJ range");
__device__ __forceinline__ int proj_ctas(int) { return kProjCtas; }
__device__ __forceinline__ int resid_base(int) { return kNormBase; }
constexpr int kSplits = 16; // local splits per (token, rank): 16 x 8 = 128 blocks
constexpr int kBlocksPerSplit = 8;
static_assert(kSplits * kBlocksPerSplit == kTopK,
              "16 local splits of 8 blocks cover one rank's share");
constexpr int kHeadGroups = kWorld; // head group g = the 16 query heads of rank g

// Item scratch, packed into [0, kAEnd) inside the first two resident Wo half pages of the OPROJ
// CTAs (ia_attn_dcp8.cuh, oproj_*): the half pages above it (2 and 3: the PROJ xq / scale / fold
// rows and the QKFIN windows, all retired before the CTA's first item) can land during the item.
// Every region starts on a 128-B boundary, so each image keeps its bank mapping. Every region is
// dead once barrier 13 of the CTA's last item has passed (the PV stores its records from registers
// before that barrier); the score image starts the second half page.
//   kAQ16Off      f16 Q image, 8 dim groups x 1 KiB
//   kAP16Off      f16 P image, 4 key groups x 1 KiB
//   kAQPreOff     next-item Q8 records (8 KiB)
//   kAK8PreOff    next-item K8 records (4 KiB)
//   kAStatsOff    1 / l and lse per head (128 B)
//   kAScoreOff    key-major score image (32 x 65 floats of a 16 x 132-float region)
constexpr uint32_t kAScoreStride = 132;

constexpr uint32_t kAScoreKeyStride = 65;
static_assert(32 * kAScoreKeyStride <= 16 * kAScoreStride,
              "key-major score image fits the score region");
constexpr int kAStatLse = 16; // stat_s[h] = 1 / l, stat_s[kAStatLse + h] = lse (head h < 16)
constexpr uint32_t kAQPreBytes = uint32_t(kMaxHeads) * 32u * 16u;
constexpr uint32_t kAK8PreBytes = uint32_t(kQ) * 32u * 16u;
// The item's f16 operand images: the 16 Q rows of the head group and the item's P, both as MMA
// A-fragment images of f16 values. sm_103a runs mma.sync m16n8k32.e4m3 as F2FP unpacks of both
// operands + two HMMA.16816, so every warp unpacked the whole Q (QK) and the whole P (PV) again;
// the images are unpacked once per item (exact: every E4M3 value is an f16 value) and the warps
// unpack only their own K / V bytes. Layout of both: [32-wide k group][k16 half hh][lane][16 B] =
// the four f16x2 A registers of HMMA hh of the group for that lane, in the k order of qmma_f16a
// (slot 2c + j
// <-> k 4c + j, slot 8 + 2c + j <-> k 4c + 2 + j, c = lane & 3).
constexpr uint32_t kAQ16Off = 0;                     // 8 dim groups x 1 KiB
constexpr uint32_t kAP16Off = kAQ16Off + 8u * 1024u; // 4 key groups x 1 KiB
// Next-item record prefetch (CTAs with more than one item): the Q8 records of the next item's head
// group (16 heads x 32 lanes x 16 B, contiguous in kQAg) and, when its split holds the step's rows,
// the 8 x 32 K8 records, bulk-copied by consumer thread 0 once the current item's f16 Q image is
// complete (every consumer has read the window by then) into kAQPreOff / kAK8PreOff on
// g_xq_bar[kAPreBar]: phase j for the CTA's item j >= 1 (phase 0 completed with the PROJ's packed
// xq page kAPreBar, which op_proj waited for; OPROJ uses g_xq_bar[0..3] only). No other bulk copy
// targets the window while the items run.
constexpr uint32_t kAQPreOff = kAP16Off + 4u * 1024u;
constexpr uint32_t kAK8PreOff = kAQPreOff + kAQPreBytes;
constexpr int kAPreBar = 4;
constexpr uint32_t kAStatsOff = kAK8PreOff + kAK8PreBytes;
// the score image starts the second resident Wo half page (26112 B = kWoHalfPageBytes, checked in
// ia_attn_dcp8.cuh)
constexpr uint32_t kAScoreOff = 26112;
constexpr uint32_t kAEnd = kAScoreOff + 16u * kAScoreStride * 4u;
static_assert(kAQ16Off % 128u == 0u && kAP16Off % 128u == 0u && kAQPreOff % 128u == 0u &&
                  kAK8PreOff % 128u == 0u && kAStatsOff % 128u == 0u && kAScoreOff % 128u == 0u,
              "item scratch regions on 128-B boundaries");
static_assert(kAStatsOff + 2u * uint32_t(kAStatLse) * 4u <= kAScoreOff && kAEnd <= kOpScratchBytes,
              "the item scratch regions are disjoint and fit the op scratch");
static_assert(
    kAPreBar >= kOprojTilesPerCta && kAPreBar < kProjPages &&
        kAQPreBytes == 2u * kConsumerThreads * 16u && kAK8PreBytes == kConsumerThreads * 16u,
    "the next-item record barrier is a PROJ xq barrier OPROJ does not use; two Q8 records "
    "and one K8 record per consumer thread");

constexpr uint32_t kKvPanelStride = kBlockTokens * kD + 16;
static_assert(kBlocksPerSplit * kKvPanelStride <= kRingSlotBytes,
              "8 KV block panels fit one ring slot");

constexpr uint32_t kOScaleOff = 8 * (1728 + 16);
constexpr uint32_t kOFoldOff = (kOScaleOff + 54 * 8 + 127) & ~127u;
constexpr int kOprojFoldPitch = 84; // rows per (warp, token) fold: up to 5 sixteen-row tiles
                                    // (the OPROJ helpers) + 4
constexpr uint32_t kORowsOff = kOFoldOff + kConsumerWarps * kQ * kOprojFoldPitch * 4;
static_assert(kORowsOff + kQ * 64 * 4 <= kOpScratchBytes, "oproj scratch fits");

constexpr int kQkGroups = kProjPageK / 32;
// PROJ: 17 heads (16 query heads + the K head) x 8 tile pairs; CTA 8 h + p streams the 7 K-page
// items of pair p of head h (tiles 16 h + 2 p, 16 h + 2 p + 1), so every tile has exactly one
// partial slot.
constexpr int kQkItemsPerHead = kQkPairs * kProjPages;
static_assert(kQkHeads == 17 && kQkItemsPerHead == 56, "PROJ head map");
__host__ __device__ constexpr int qk_head_of_cta(int cta) { return cta / kQkPairs; }
__host__ __device__ constexpr int qk_head_base(int h) { return h * kQkPairs; }
// Two QKFIN CTAs per head h: CTA kQkfinBase + h runs tokens 0..3, CTA kQkfinBase + kQkHeads + h
// tokens 4..7.
__device__ __forceinline__ int qkfin_cta_head(int cta, int) {
  return cta >= kQkfinBase && cta < kQkfinBase + 2 * kQkHeads ? (cta - kQkfinBase) % kQkHeads : -1;
}
__host__ __device__ constexpr int qk_pair_begin(int, int local_cta) {
  return local_cta * kProjPages;
}
__host__ __device__ constexpr int qk_pair_end(int, int local_cta) {
  return (local_cta + 1) * kProjPages;
}
__host__ __device__ constexpr int qk_pair_slot(int, int, int) { return 0; }
// Partial slots of a tile: its pair's one CTA.
__device__ __forceinline__ int qk_tile_slots(int) { return 1; }
constexpr int kQkMaxItems = kProjPages; // items per PROJ CTA: the pair's 7 K pages

// Page 1's bf16 weight-scale block of PROJ item i (at most four items per CTA) in op scratch,
// between the packed xq pages and the PROJ fold: page 0 (fragments + scales) and page 1's fragments
// fill the ring slot exactly.
constexpr uint32_t kQkScaleBytes = kQkPageBytes - kQkFragBytes;
// DCP8 PROJ scratch: up to 7 packed xq pages [0, 62720), the 7 page-1 scale blocks, then the PROJ
// fold.
constexpr uint32_t kQkWscOff = kQkMaxItems * arena::kXqPkPage;
constexpr uint32_t kQkFoldOff = (kQkWscOff + kQkMaxItems * 1024u + 127u) & ~127u;
static_assert(proj::kNormStageBytes <= kQkWscOff && kQkScaleBytes == 1024 &&
                  kQkWscOff + kQkMaxItems * kQkScaleBytes <= kQkFoldOff,
              "page-1 scale blocks fit between the xq pages / NORM rows and the PROJ fold");
// The CTA's PROJ pages i0 .. i1 - 1 (of its kQkMaxItems items; every producer thread calls it). The
// first kQkFirstPages pages take the fresh ring without a wait, so the producers issue them right
// after the launch's barrier, before anything that waits on the selection records; the others
// follow as the consumers release their slots.
constexpr int kQkFirstPages = kRingSlots;
static_assert(kQkFirstPages <= kQkMaxItems, "the first ring of PROJ pages");
__device__ __forceinline__ void produce_qk_pages(Producer &prod, const uint8_t *qk_pages, int cta,
                                                 uint32_t wsc_s, int i0, int i1) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
#pragma unroll 1
  for (int item = begin + i0; item < begin + i1 && item < end; ++item) {
    const int pair = item / kProjPages, ks = item - pair * kProjPages;
    const int tile0 = 16 * h + 2 * pair;
    const int page0 = tile0 * kProjPages + ks;
    const int page1 = page0 + kProjPages;
    prod.wait_empty();
    const uint32_t slot = prod.item & (kRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    if (prod.ptid == 0) {
      mbar_arrive_expect_tx(full, 2 * kQkPageBytes);
      const uint32_t dst = prod.ring.ring_s + slot * kRingSlotBytes;
      const uint8_t *src1 = qk_pages + size_t(page1) * kQkPageBytes;
      bulk_g2s_hint(dst, qk_pages + size_t(page0) * kQkPageBytes, kQkPageBytes, full, prod.policy);
      bulk_g2s_hint(dst + kQkPageBytes, src1, kQkFragBytes, full, prod.policy);
      bulk_g2s_hint(wsc_s + uint32_t(item - begin) * kQkScaleBytes, src1 + kQkFragBytes,
                    kQkScaleBytes, full, prod.policy);
    } else if ((prod.ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++prod.item;
  }
}

// Late PROJ CTAs: the CTAs of the last three PROJ heads (Q heads 14, 15 and the K head), the
// highest PROJ block ids, which the block scheduler dispatches last (as the predecessor MoE's last
// CTAs leave their SMs). Their producers issue the first ring of PROJ pages ahead of the launch
// barrier, and their consumers L2-prefetch the PROJ tail pages once the xq pages are issued.
constexpr int kProjLateCta0 = kProjCtas - 3 * kQkPairs;
static_assert(kProjLateCta0 > kNormBase + kQ * proj::kNormAttnSlices && kProjLateCta0 >= kOprojCtas,
              "the late PROJ CTAs run neither the attention NORM nor an OPROJ part");
// L2 prefetch of the CTA's PROJ items kQkFirstPages.. (the pages the producers issue only as the
// consumers release ring slots 0..2), one 128-B line per consumer thread and step, right after the
// packed xq pages are issued: the NORM has consumed the predecessor MoE's output by then, so the
// PROJ tail's weight stream starts while pages 0..2 are consumed instead of after, without
// competing with the MoE's own stream, and behind the xq copies. A hint only: no data changes.
__device__ __forceinline__ void proj_tail_prefetch_l2(const uint8_t *qk_pages, int cta, int tid) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  constexpr int kLinesPerPage = int(kQkPageBytes / 128u);
  constexpr int kLines = (kQkMaxItems - kQkFirstPages) * 2 * kLinesPerPage;
  static_assert(kQkPageBytes % 128u == 0u, "whole 128-B lines per PROJ page");
#pragma unroll 1
  for (int l = tid; l < kLines; l += kConsumerThreads) {
    const int i = l / (2 * kLinesPerPage), r = l - i * (2 * kLinesPerPage);
    const int item = begin + kQkFirstPages + i;
    if (item >= end)
      break;
    const int pair = item / kProjPages, ks = item - pair * kProjPages;
    const int page = (16 * h + 2 * pair + (r >= kLinesPerPage ? 1 : 0)) * kProjPages + ks;
    const uint8_t *p = qk_pages + size_t(page) * kQkPageBytes +
                       size_t(r >= kLinesPerPage ? r - kLinesPerPage : r) * 128u;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
  }
}

// (defined with the item helpers below)
__device__ __forceinline__ void b_f16_from_e4m3(uint32_t b0, uint32_t b1, uint32_t (&bh)[4]);
__device__ __forceinline__ void qmma_zero_f16b(float (&d)[4], const uint4 &a,
                                               const uint32_t (&bh)[4]);

// act_s: packed xq page (kXqPkRow): B words k 4c.., 16 + 4c.. of row lane >> 2 = the 8 bytes at 8c
// of the group. The activation fragment is the B operand of both pages' MMAs: sm_103a runs each
// e4m3 mma.sync as F2FP unpacks of both operands + two HMMA.16816, so the B bytes are unpacked to
// f16 once here and both steps run qmma_zero_f16b (the same two HMMAs in the same k order, zero C
// first): 20 instead of 24 F2FP per step.
__device__ __forceinline__ void qk_mx_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off,
                                            uint32_t wsc1_s, int g, uint32_t act_s,
                                            uint32_t act_stride, uint32_t scl_s, int act_group,
                                            int lane, float (&run0)[4], float (&run1)[4]) {
  const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
  const uint4 a0 = lds_128(page0_s + off), a1 = lds_128(page1_s + off);
  const uint2 bw = lds_64(act_s + uint32_t(lane >> 2) * act_stride + uint32_t(act_group) * 32u +
                          uint32_t(lane & 3) * 8u);
  uint32_t bh[4];
  b_f16_from_e4m3(bw.x, bw.y, bh);
  float sa0_lo, sa0_hi, sa1_lo, sa1_hi, sb_lo, sb_hi;
  wt_scale_pair_bf(page0_s, scale_off, g, lane, sa0_lo, sa0_hi);
  wt_scale_pair_bf(wsc1_s, 0u, g, lane, sa1_lo, sa1_hi);
  act_scale_pair_bf(scl_s, act_group, lane, sb_lo, sb_hi);
  float d0[4], d1[4];
  qmma_zero_f16b(d0, a0, bh);
  qmma_zero_f16b(d1, a1, bh);
  ia_scaled_accumulate_quad(run0, d0, sa0_lo, sa0_hi, sb_lo, sb_hi);
  ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo, sb_hi);
}

__device__ __forceinline__ uint64_t *qk_part_base(uint8_t *arena, int h, int slot, int tok) {
  return reinterpret_cast<uint64_t *>(arena + arena::qk_part_off(h, slot, tok));
}
__device__ __forceinline__ uint64_t *qk_part_at(uint8_t *arena, int tile, int slot, int tok,
                                                int row) {
  return qk_part_base(arena, tile >> 4, slot, tok) + ((row & 7) >> 2) * 128 +
         4 * (2 * (tile & 15) + (row >> 3)) + (row & 3);
}
__device__ __forceinline__ void qk_part_store(uint64_t *dst, float v, uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(v)) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
}
__device__ __forceinline__ float qk_rec_val(uint64_t r) { return __uint_as_float(uint32_t(r)); }
static_assert(
    arena::qk_part_off(kMaxHeads, 2, kQ - 1) + 256 * 8 <= arena::kXqAttn &&
        arena::kQkPart % 16 == 0 &&
        arena::qk_part_off(0, 0, 1) - arena::qk_part_off(0, 0, 0) == arena::kQkPartTok,
    "QK partial records (17 heads x 3 slots x 256 x 8 B per token) fit their token-major region");

constexpr int kQkFold2Pitch = 36;
constexpr int kQkFold4Pitch = 68;

__device__ __forceinline__ void qk_flush2(uint8_t *smem, uint8_t *arena, int tile0, int slot0,
                                          int tile1, int slot1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4],
                                          uint32_t epoch) {
  float *fold = reinterpret_cast<float *>(smem + kQkFoldOff);
  store_partial(fold, kQkFold2Pitch, warp, 0, lane, run0);
  store_partial(fold, kQkFold2Pitch, warp, 1, lane, run1);
  consumer_sync();
  const int tok = tid >> 5, row = tid & 31;
  const int tile = row < 16 ? tile0 : tile1;
  const int slot = row < 16 ? slot0 : slot1;
  qk_part_store(qk_part_at(arena, tile, slot, tok, row & 15),
                fold_partials(fold, kQkFold2Pitch, tok, row), epoch);
  consumer_sync();
}

static_assert(kQkFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 <= kOpScratchBytes,
              "projection fold fits op scratch");

// Packed xq pages of a PROJ CTA (n <= kQkMaxItems items; page i lands at proj::kActOff + i x
// kXqPkPage): lane 0 of consumer warps w < n each poll replica (cta + w) & 3 of kCntXqAttnReady for
// target (kQ x kNormAttnSlices x epoch = 16 epoch; every attention NORM CTA adds 1 to all four
// replicas with relaxed red.add behind one fence.acq_rel.gpu, so any one replica at the target
// witnesses all 16 release fences) while watching the shared flag issued. A poller whose replica
// reaches the target executes fence.acquire.gpu and then atomicExch(issued, 1): the thread that
// flips the flag 0 -> 1 is the one issuer, every other poller returns; a poller that finds the flag
// set inside its loop returns without a fence (the pages reach the consumer threads through xq_bar,
// not through this counter). The issuer executes fence.proxy.async.global (generic-proxy stores of
// the NORM CTAs -> async-proxy bulk reads) and issues every page in order: arrive.expect_tx of
// kXqPkPage bytes on xq_bar[i] (count 1, armed once per launch) and the bulk copy of packed page
// (ks0 + i) mod kProjPages from kXqAttnPk; op_proj waits xq_bar[i] at parity 0. The flag is zeroed
// once by the launch's setup block ahead of its __syncthreads and claimed once per launch.
__device__ __forceinline__ void proj_xq_issue_first_ready(uint8_t *smem, uint8_t *arena,
                                                          uint32_t xq_bar, int cta, int w,
                                                          uint32_t target, uint32_t *issued) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  const int n = end - begin;
  if (w >= n)
    return;
  const Counter c = rep_counter(arena, kCntXqAttnReady, cta + w);
  const volatile uint32_t *flag = issued;
  while (!c.reached(target)) {
    if (*flag != 0u)
      return;
  }
  fence_acquire_gpu();
  if (atomicExch(issued, 1u) != 0u)
    return;
  asm volatile("fence.proxy.async.global;" ::: "memory");
  const int ks0 = begin % kProjPages;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const int ks = ks0 + i < kProjPages ? ks0 + i : ks0 + i - kProjPages;
    const uint32_t bar = xq_bar + 8u * uint32_t(i);
    mbar_arrive_expect_tx(bar, arena::kXqPkPage);
    bulk_g2s(smem_u32(smem + proj::kActOff) + uint32_t(i) * arena::kXqPkPage,
             arena + arena::kXqAttnPk + size_t(ks) * arena::kXqPkPage, arena::kXqPkPage, bar);
  }
}

__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(uint32_t v);
__device__ __forceinline__ void hmma_f16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1);
__device__ __forceinline__ void hmma_f16_zero(float (&d)[4], const uint4 &a, uint32_t b0,
                                              uint32_t b1);
// The warp's register image of one PROJ item: both pages' A fragments and page 0's scales (the
// ring-slot bytes op_proj reads before it releases the slot).
struct ProjItemRegs {
  uint4 wa0[4], wa1[4];
  float sa0_lo[4], sa0_hi[4];
};
__device__ __forceinline__ void proj_item_load(uint32_t slot_s, int warp, int lane,
                                               ProjItemRegs &r) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kQkGroups);
#pragma unroll
  for (int g4 = 0; g4 < 4; ++g4) {
    const int g = warp * 4 + g4;
    const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
    r.wa0[g4] = lds_128(slot_s + off);
    r.wa1[g4] = lds_128(slot_s + kQkPageBytes + off);
    wt_scale_pair_bf(slot_s, kScaleOff, g, lane, r.sa0_lo[g4], r.sa0_hi[g4]);
  }
}
// The f16 A operands of one register image: qmma_zero_f16b's unpack (the same cvt of the same
// bytes), done ahead of the packed xq pages for the early items.
struct ProjItemF16 {
  uint4 lo0[4], hi0[4], lo1[4], hi1[4];
  float sa0_lo[4], sa0_hi[4];
};
__device__ __forceinline__ void proj_item_unpack(const ProjItemRegs &r, ProjItemF16 &f) {
#pragma unroll
  for (int g4 = 0; g4 < 4; ++g4) {
    const uint4 a = r.wa0[g4], b = r.wa1[g4];
    f.lo0[g4] = make_uint4(f16x2_from_e4m3x2(a.x), f16x2_from_e4m3x2(a.y), f16x2_from_e4m3x2(a.z),
                           f16x2_from_e4m3x2(a.w));
    f.hi0[g4] = make_uint4(f16x2_from_e4m3x2(a.x >> 16), f16x2_from_e4m3x2(a.y >> 16),
                           f16x2_from_e4m3x2(a.z >> 16), f16x2_from_e4m3x2(a.w >> 16));
    f.lo1[g4] = make_uint4(f16x2_from_e4m3x2(b.x), f16x2_from_e4m3x2(b.y), f16x2_from_e4m3x2(b.z),
                           f16x2_from_e4m3x2(b.w));
    f.hi1[g4] = make_uint4(f16x2_from_e4m3x2(b.x >> 16), f16x2_from_e4m3x2(b.y >> 16),
                           f16x2_from_e4m3x2(b.z >> 16), f16x2_from_e4m3x2(b.w >> 16));
    f.sa0_lo[g4] = r.sa0_lo[g4];
    f.sa0_hi[g4] = r.sa0_hi[g4];
  }
}
// The MMAs and scaled accumulation of one PROJ item (item index i of the CTA's items) from the
// packed xq page and page 1's scale block: the same steps in the same order as qk_mx_step2. Regs is
// the item's register image (its A operands are unpacked here, qmma_zero_f16b) or its unpacked
// operands (ProjItemF16: the same HMMAs on the same f16 registers).
template <typename Regs>
__device__ __forceinline__ void proj_item_mma(uint8_t *smem, uint32_t act_s, int i, int warp,
                                              int lane, const Regs &r, float (&run0)[4],
                                              float (&run1)[4]) {
  const uint32_t page_s = act_s + uint32_t(i) * arena::kXqPkPage;
  const uint32_t wsc1_s = smem_u32(smem + kQkWscOff) + uint32_t(i) * kQkScaleBytes;
#pragma unroll
  for (int g4 = 0; g4 < 4; ++g4) {
    const int g = warp * 4 + g4;
    const uint2 bw = lds_64(page_s + uint32_t(lane >> 2) * arena::kXqPkRow + uint32_t(g) * 32u +
                            uint32_t(lane & 3) * 8u);
    uint32_t bh[4];
    b_f16_from_e4m3(bw.x, bw.y, bh);
    float sa1_lo, sa1_hi, sb_lo, sb_hi;
    wt_scale_pair_bf(wsc1_s, 0u, g, lane, sa1_lo, sa1_hi);
    act_scale_pair_bf(page_s + arena::kXqPkScaleOff, g, lane, sb_lo, sb_hi);
    float d0[4], d1[4];
    if constexpr (sizeof(Regs) == sizeof(ProjItemF16)) {
      hmma_f16_zero(d0, r.lo0[g4], bh[0], bh[1]);
      hmma_f16(d0, r.hi0[g4], bh[2], bh[3]);
      hmma_f16_zero(d1, r.lo1[g4], bh[0], bh[1]);
      hmma_f16(d1, r.hi1[g4], bh[2], bh[3]);
    } else {
      qmma_zero_f16b(d0, r.wa0[g4], bh);
      qmma_zero_f16b(d1, r.wa1[g4], bh);
    }
    ia_scaled_accumulate_quad(run0, d0, r.sa0_lo[g4], r.sa0_hi[g4], sb_lo, sb_hi);
    ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo, sb_hi);
  }
}
// PROJ items whose operands are taken before the packed xq pages are awaited: their ring slots
// return to the producer at once, so the CTA's items kQkFirstPages.. (which the first ring cannot
// hold) stream into those slots while the NORM still runs instead of after the xq pages land, and
// their A operands are unpacked to f16 in that wait as well. kProjPreItems = kQkMaxItems -
// kQkFirstPages: every later item finds a free slot.
constexpr int kProjPreItems = kQkMaxItems - kQkFirstPages;
static_assert(kProjPreItems >= 0 && kProjPreItems <= kQkFirstPages,
              "the early images free the slots of the items past the first ring");
// op_proj with the early slot release: xq_issue (lane 0 of warps 0 and 1, then a consumer
// barrier) runs between the early operands and the MMAs. Every item's arithmetic and the item
// order do not depend on where xq_issue runs.
template <typename XqIssue>
__device__ __forceinline__ void op_proj(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                        uint8_t *arena, uint32_t xq_bar, uint32_t epoch, int cta,
                                        int tid, int lane, int warp, XqIssue &&xq_issue) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  static_assert(
      kQkGroups == 32 && kQkMaxItems * arena::kXqPkPage <= kQkWscOff,
      "packed xq pages of a PROJ CTA (at most kQkMaxItems items) fit below the PROJ scratch");
  const uint32_t act_s = smem_u32(smem + proj::kActOff);
  const int pair = begin / kProjPages;
  const int n = end - begin;
  ProjItemRegs img[kProjPreItems > 0 ? kProjPreItems : 1];
  ProjItemF16 pre[kProjPreItems > 0 ? kProjPreItems : 1];
#pragma unroll
  for (int i = 0; i < kProjPreItems; ++i)
    if (i < n) {
      proj_item_load(cons.acquire(), warp, lane, img[i]);
      cons.release(lane);
    }
#pragma unroll
  for (int i = 0; i < kProjPreItems; ++i)
    if (i < n)
      proj_item_unpack(img[i], pre[i]);
  xq_issue();
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kProjPreItems; ++i)
    if (i < n) {
      mbar_wait(xq_bar + 8u * uint32_t(i), 0);
      proj_item_mma(smem, act_s, i, warp, lane, pre[i], run0, run1);
    }
#pragma unroll 1
  for (int i = kProjPreItems; i < n; ++i) {
    mbar_wait(xq_bar + 8u * uint32_t(i), 0);
    ProjItemRegs r;
    proj_item_load(cons.acquire(), warp, lane, r);
    cons.release(lane);
    proj_item_mma(smem, act_s, i, warp, lane, r, run0, run1);
  }
  cp_async_wait_all();
  const int tile0 = 16 * h + 2 * pair;
  const int slot = qk_pair_slot(h, lc, pair);
  qk_flush2(smem, arena, tile0, slot, tile0 + 1, slot, tid, lane, warp, run0, run1, epoch);
}

constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kQ * 16 * 4;
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4;
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");

constexpr uint32_t kQfPreRopeOff =
    (kQkFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 + 127u) & ~127u;
constexpr uint32_t kQfPreGammaOff = kQfPreRopeOff + kQ * kR * 4;
static_assert(kQfPreRopeOff >= kQkFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 &&
                  kQfPreRopeOff >= proj::kScratchBytes && kQfPreRopeOff % 16 == 0,
              "QKFIN operand window is disjoint from every PROJ scratch user");
static_assert(kQfPreGammaOff + kD * 2 <= kOpScratchBytes, "QKFIN operand window fits op scratch");

__device__ __forceinline__ void qkfin_operands_issue(const MegaArgs &a, uint8_t *smem, int h,
                                                     int64_t pos, int tid, int H) {
  const bool is_k = h == H;
  if (tid < 128) {
    const int t = tid >> 4, i = tid & 15;
    cp_async_16(smem_u32(smem + kQfPreRopeOff) + uint32_t(t * kR * 4 + i * 16),
                a.rope + pos * kR + i * 4);
  }
  if (tid < kD / 8) {
    const __nv_bfloat16 *gamma = is_k ? a.k_gamma : a.q_gamma;
    cp_async_16(smem_u32(smem + kQfPreGammaOff) + uint32_t(tid * 16), gamma + tid * 8);
  }
  cp_async_commit();
}

__device__ __forceinline__ float qk_torch_mean(uint4 raw, bool is_k, int lane) {
  const int src0 = lane >> 1, src1 = src0 + 16;
  const bool odd = lane & 1;
  const uint32_t a0 = __shfl_sync(0xffffffffu, raw.x, src0);
  const uint32_t a1 = __shfl_sync(0xffffffffu, raw.y, src0);
  const uint32_t a2 = __shfl_sync(0xffffffffu, raw.z, src0);
  const uint32_t a3 = __shfl_sync(0xffffffffu, raw.w, src0);
  const uint32_t b0 = __shfl_sync(0xffffffffu, raw.x, src1);
  const uint32_t b1 = __shfl_sync(0xffffffffu, raw.y, src1);
  const uint32_t b2 = __shfl_sync(0xffffffffu, raw.z, src1);
  const uint32_t b3 = __shfl_sync(0xffffffffu, raw.w, src1);
  const uint32_t ap = odd ? a2 : a0, aq = odd ? a3 : a1;
  const uint32_t bp = odd ? b2 : b0, bq = odd ? b3 : b1;
  const float av[4] = {bf16_lo(ap), bf16_hi(ap), bf16_lo(aq), bf16_hi(aq)};
  const float bv[4] = {bf16_lo(bp), bf16_hi(bp), bf16_lo(bq), bf16_hi(bq)};
  float as[4], bs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    as[i] = __fmul_rn(av[i], av[i]); // == 0 + x * x bitwise (a square is +0, positive, +Inf or NaN)
    bs[i] = __fmul_rn(bv[i], bv[i]);
  }
  float val;
  if (is_k) {
    const float x = __fadd_rn(__fadd_rn(__fadd_rn(as[0], as[1]), as[2]), as[3]);
    const float y = __fadd_rn(__fadd_rn(__fadd_rn(bs[0], bs[1]), bs[2]), bs[3]);
    val = __fadd_rn(x, y);
  } else {
    const float x0 = __fadd_rn(as[0], bs[0]), x1 = __fadd_rn(as[1], bs[1]);
    const float x2 = __fadd_rn(as[2], bs[2]), x3 = __fadd_rn(as[3], bs[3]);
    val = __fadd_rn(__fadd_rn(__fadd_rn(x0, x1), x2), x3);
  }
  return torch_tree_mean<kD>(val, lane);
}

// L1 prefetch of the block-table entries of request rid's pages 0 .. npages - 1 (a hint only):
// thread i of n takes the 128-B lines i, i + n, ... of the row's span.
__device__ __forceinline__ void block_table_prefetch_l1(const MegaArgs &a, int rid, int npages,
                                                        int i, int n) {
  if (npages <= 0)
    return;
  const int32_t *row = a.block_tables + int64_t(rid) * a.table_pitch;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(row) & ~uintptr_t(127);
  const uintptr_t hi = reinterpret_cast<uintptr_t>(row + (npages - 1));
#pragma unroll 1
  for (uintptr_t p = lo + uintptr_t(i) * 128u; p <= hi; p += uintptr_t(n) * 128u)
    asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}

// QKFIN of head h on the CTA's token half (warps 4 half .. 4 half + 3, one token per warp). Each
// warp polls its partial records until all of them carry the call's epoch (warp-uniform
// __all_sync), then computes the head row (norm / RoPE / E4M3) once from those records and stores
// it. The four warps of the other token half run the same code as a warm pass (warm: no poll, every
// global store predicated off; they read only the CTA's own smem windows and shuffle within the
// warp), so the real warps find the code fetched. early: the pre-PROJ warm pass of all eight warps
// (the body calls op_qkfin from one call site in a two-pass loop: pass 0 before the CTA's PROJ,
// while its consumers would wait for the NORM image anyway, pass 1 after the PROJ), so the
// once-per-CTA norm / RoPE / E4M3 / all-gather code is fetched before the head's partial records
// can arrive. It is a warm pass (no poll, every global store predicated off).
// qkfin_operands_issue's cp.async into the rope / gamma windows may still be in flight then, so it
// reads stand-in windows inside the PROJ fold rows (no writer until op_proj's flush, which follows
// in pass 1): the same instructions on other base addresses.
constexpr uint32_t kQfEarlyRopeOff = kQkFoldOff;
constexpr uint32_t kQfEarlyGammaOff = kQkFoldOff + uint32_t(kQ * kR * 4);
static_assert(kQfEarlyGammaOff % 16u == 0u &&
                  kQfEarlyGammaOff + kD * 2 <= kQkFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4,
              "the early warm pass's stand-in rope / gamma windows lie inside the PROJ fold rows");
__device__ __forceinline__ void op_qkfin(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                         uint32_t epoch, int cta, int h, int tid, int lane,
                                         int warp, int H, bool early = false) {
  const bool is_k = (h == H);
  const int kpast = is_k ? past_of(a) : 0;

  __nv_bfloat16 *gamma_s =
      reinterpret_cast<__nv_bfloat16 *>(smem + (early ? kQfEarlyGammaOff : kQfPreGammaOff));
  const bool warm = early || (warp >> 2) != (cta - kQkfinBase) / kQkHeads;

  const int tok = warp;
  const int ti = 16 * h + (lane >> 1);
  static_assert(torch_reduce_bw(kQ * 16, kD) == 32 && torch_reduce_bw(kQ * 9, kD) == 32 &&
                    torch_reduce_bw(kQ, kD) == 64,
                "qk norm layouts");
  const uint64_t *part = qk_part_base(arena, h, 0, tok) + 4 * lane;
  const int slots = qk_tile_slots(ti);
  const float *rope_s =
      reinterpret_cast<const float *>(smem + (early ? kQfEarlyRopeOff : kQfPreRopeOff)) + tok * kR;
  uint64_t lo[3][4], hi[3][4];
  uint32_t pending = 0u;
#pragma unroll
  for (int s = 0; s < 3; ++s)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      lo[s][q] = 0u;
      hi[s][q] = 0u;
      if (s < slots) {
        ld_rec_gpu(part + s * (kQ * 256) + (q >> 1) * 128 + (q & 1) * 2, lo[s][q], hi[s][q]);
        pending |= 1u << (4 * s + q);
      }
    }
  // The K row's pool slot (K head, not in the early warm pass), loaded behind the first record
  // loads: its dependent request-id / block-table round trips overlap the record poll.
  const int kslot = is_k && !early ? pool_block_slot(a, (kpast + tok) / kBlockTokens) : 0;
  // Poll until every record of the warp carries the epoch (the warm pass: one check, then on),
  // then compute once: the reload of a missing record follows its check directly (no compute in
  // between), and the norm / RoPE / E4M3 below runs once on the final records (the warm pass runs
  // the same instructions on whatever the records hold).
#pragma unroll 1
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int s = 0; s < 3; ++s)
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if (((pending >> (4 * s + q)) & 1u) &&
            (uint32_t(lo[s][q] >> 32) != epoch || uint32_t(hi[s][q] >> 32) != epoch))
          miss |= 1u << (4 * s + q);
    if (warm || __all_sync(0xffffffffu, miss == 0u))
      break;
#pragma unroll
    for (int s = 0; s < 3; ++s)
#pragma unroll
      for (int q = 0; q < 4; ++q)
        if ((miss >> (4 * s + q)) & 1u)
          ld_rec_gpu(part + s * (kQ * 256) + (q >> 1) * 128 + (q & 1) * 2, lo[s][q], hi[s][q]);
    pending = miss;
  }
  uint4 raw;
  {
    float4 v0 = make_float4(qk_rec_val(lo[0][0]), qk_rec_val(hi[0][0]), qk_rec_val(lo[0][1]),
                            qk_rec_val(hi[0][1]));
    float4 v1 = make_float4(qk_rec_val(lo[0][2]), qk_rec_val(hi[0][2]), qk_rec_val(lo[0][3]),
                            qk_rec_val(hi[0][3]));
#pragma unroll
    for (int s = 1; s < 3; ++s) {
      if (s < slots) {
        const float4 w0 = make_float4(qk_rec_val(lo[s][0]), qk_rec_val(hi[s][0]),
                                      qk_rec_val(lo[s][1]), qk_rec_val(hi[s][1]));
        const float4 w1 = make_float4(qk_rec_val(lo[s][2]), qk_rec_val(hi[s][2]),
                                      qk_rec_val(lo[s][3]), qk_rec_val(hi[s][3]));
        v0.x = __fadd_rn(v0.x, w0.x);
        v0.y = __fadd_rn(v0.y, w0.y);
        v0.z = __fadd_rn(v0.z, w0.z);
        v0.w = __fadd_rn(v0.w, w0.w);
        v1.x = __fadd_rn(v1.x, w1.x);
        v1.y = __fadd_rn(v1.y, w1.y);
        v1.z = __fadd_rn(v1.z, w1.z);
        v1.w = __fadd_rn(v1.w, w1.w);
      }
    }
    raw.x = pack_bf16x2(v0.x, v0.y);
    raw.y = pack_bf16x2(v0.z, v0.w);
    raw.z = pack_bf16x2(v1.x, v1.y);
    raw.w = pack_bf16x2(v1.z, v1.w);
  }

  const float mean = qk_torch_mean(raw, is_k, lane);
  const float rs = gemma_rs_mean(mean, kRmsNormEps);
  float v[8], n[8];
  {
    const uint4 gg = *reinterpret_cast<const uint4 *>(gamma_s + lane * 8);
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      n[2 * j] = gemma_apply(bf16_lo(rw[j]), rs, bf16_lo(gw[j]));
      n[2 * j + 1] = gemma_apply(bf16_hi(rw[j]), rs, bf16_hi(gw[j]));
    }
  }
  if (lane < 8) {
    const bool lo4 = lane < 4;
    const int partner = lo4 ? lane + 4 : lane - 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const int d = (lo4 ? lane : lane - 4) * 8 + i;
      const float c = rope_s[d], sn = rope_s[32 + d];
      float oa, ob;
      if (lo4) {
        rope_pair(n[i], other, c, sn, oa, ob);
        v[i] = oa;
      } else {
        rope_pair(other, n[i], c, sn, oa, ob);
        v[i] = ob;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = n[i];
  }
  const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) | (e4m3x2_from_f32(v[2], v[3]) << 16);
  const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) | (e4m3x2_from_f32(v[6], v[7]) << 16);
  // consumed here, so that a warm pass (its stores predicated off) still executes the packing
  asm volatile("" ::"r"(qlo), "r"(qhi));

  if (is_k) {
    // kK8Rec: the step's K rows of this rank's ATTN items. Stored before the K row's pool store,
    // which has no reader in this call (the items gather only the rows below past from the pool).
    coll::st_rec_gpu_if(!warm, arena + arena::k8_rec_off(tok, lane), qlo, qhi, 0u, epoch);
    // The step's K row goes to its block's slot (kslot) in the request's page of the K pool.
    const int pos = kpast + tok, b = pos / kBlockTokens;
    uint8_t *row_c =
        a.cache + (size_t(kslot) * kBlockTokens + (pos % kBlockTokens)) * kD + lane * 8;
    coll::st_u32x2_if(!warm && (kHeadParallelAttention || block_owner(b) == a.rank), row_c, qlo,
                      qhi);
  } else {
    // Q all-gather (hop 1): the Q8 records of global head 16 rank + h to every rank (unrolled: the
    // eight peer bases are static parameter-bank operands and the eight 16-B stores issue back to
    // back).
    const int gh = head_base_of_rank(a.rank) + h;
    if constexpr (kHeadParallelAttention) {
      coll::st_rec_gpu_if(!warm, arena + arena::qag_off(tok, gh, lane), qlo, qhi, 0u, epoch);
    } else {
#pragma unroll
      for (int r = 0; r < kWorld; ++r)
        coll::st_rec_if(!warm, a.peers[r] + arena::qag_off(tok, gh, lane), qlo, qhi, 0u, epoch);
    }
  }
}

__device__ __forceinline__ float a4_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// E4M3 pair (low byte -> low half) -> f16x2, exact.
__device__ __forceinline__ uint32_t f16x2_from_e4m3x2(uint32_t v) {
  uint32_t r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(uint16_t(v & 0xffffu)));
  return r;
}
__device__ __forceinline__ void hmma_f16(float (&d)[4], const uint4 &a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// One m16n8k32 E4M3 step (qmma) with the A operand already in f16: a_lo / a_hi = the f16 A
// registers of k 0..15 / 16..31 of the step (kAQ16Off / kAP16Off order), b0 / b1 = the E4M3 B
// registers (k 4c .. 4c + 3 / 16 + 4c .., column lane >> 2). The same two HMMA.16816 in the same k
// order as sm_103a's expansion of the e4m3 mma.sync: the B bytes 4c + {0, 1} take slots 2c + {0,
// 1}, 4c + {2, 3} slots 8 + 2c + {0, 1}, exactly as the A image.
__device__ __forceinline__ void qmma_f16a(float (&d)[4], const uint4 &a_lo, const uint4 &a_hi,
                                          uint32_t b0, uint32_t b1) {
  // the e4m3 instruction's own expansion: the low halves of every operand word first, the high
  // halves second, both from a zero accumulator, and the running sum added last
  float t[4];
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(t[0]), "=f"(t[1]), "=f"(t[2]), "=f"(t[3])
               : "r"(a_lo.x), "r"(a_lo.y), "r"(a_lo.z), "r"(a_lo.w), "r"(f16x2_from_e4m3x2(b0)),
                 "r"(f16x2_from_e4m3x2(b1)), "f"(z));
  hmma_f16(t, a_hi, f16x2_from_e4m3x2(b0 >> 16), f16x2_from_e4m3x2(b1 >> 16));
  // d[i] + t[i] as two packed adds (each lane of add.rn.f32x2 is the same IEEE add.rn.f32)
  asm("{\n"
      " .reg .b64 vd0, vd1, vt0, vt1;\n"
      " mov.b64 vd0, {%0, %1};\n"
      " mov.b64 vd1, {%2, %3};\n"
      " mov.b64 vt0, {%4, %5};\n"
      " mov.b64 vt1, {%6, %7};\n"
      " add.rn.f32x2 vd0, vd0, vt0;\n"
      " add.rn.f32x2 vd1, vd1, vt1;\n"
      " mov.b64 {%0, %1}, vd0;\n"
      " mov.b64 {%2, %3}, vd1;\n"
      "}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "f"(t[0]), "f"(t[1]), "f"(t[2]), "f"(t[3]));
}

__device__ __forceinline__ void hmma_f16_zero(float (&d)[4], const uint4 &a, uint32_t b0,
                                              uint32_t b1) {
  const float z = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "f"(z));
}
// The B operand of one E4M3 k32 step (b0: k 4c .. 4c + 3, b1: k 16 + 4c ..) as the f16 B registers
// of its two HMMAs.
__device__ __forceinline__ void b_f16_from_e4m3(uint32_t b0, uint32_t b1, uint32_t (&bh)[4]) {
  bh[0] = f16x2_from_e4m3x2(b0);
  bh[1] = f16x2_from_e4m3x2(b1);
  bh[2] = f16x2_from_e4m3x2(b0 >> 16);
  bh[3] = f16x2_from_e4m3x2(b1 >> 16);
}
// qmma_zero with the B operand already in f16 (b_f16_from_e4m3): the E4M3 A registers (rows g / g +
// 8, k 4c .. 4c + 3 and 16 + 4c ..) are unpacked here into the two HMMAs' f16 A registers in the
// same k order (bytes 4c + {0, 1} -> slots 2c + {0, 1}, 4c + {2, 3} -> 8 + 2c + {0, 1}).
__device__ __forceinline__ void qmma_zero_f16b(float (&d)[4], const uint4 &a,
                                               const uint32_t (&bh)[4]) {
  const uint4 a_lo = make_uint4(f16x2_from_e4m3x2(a.x), f16x2_from_e4m3x2(a.y),
                                f16x2_from_e4m3x2(a.z), f16x2_from_e4m3x2(a.w));
  const uint4 a_hi = make_uint4(f16x2_from_e4m3x2(a.x >> 16), f16x2_from_e4m3x2(a.y >> 16),
                                f16x2_from_e4m3x2(a.z >> 16), f16x2_from_e4m3x2(a.w >> 16));
  hmma_f16_zero(d, a_lo, bh[0], bh[1]);
  hmma_f16(d, a_hi, bh[2], bh[3]);
}

// The split softmax of heads h0 = warp (< 8) and h1 = h0 + 8 (keys 4 lane .. 4 lane + 3 of each),
// the two heads' chains interleaved; per head the arithmetic and its order are softmax_prod_head's
// (exact split maximum, P = E4M3(exp2(s - m)), l over the unrounded p in the same summation order,
// 1 / l and the log2 lse in lane 0). P goes to the f16 P image (kAP16Off): lane's four keys of both
// heads are one 16-B A chunk (key group lane >> 3, half (lane >> 2) & 1, fragment lane 4 h0 + (lane
// & 3): slots {h0 keys 0,1; h1 keys 0,1; h0 keys 2,3; h1 keys 2,3}).
__device__ __forceinline__ void softmax_prod_heads2(const float *score, uint32_t p16_s,
                                                    float *stat_s, const bool (&sv)[4], int h0,
                                                    int lane, float c) {
  const int h1 = h0 + 8;
  float s0[4], s1[4];
  float m0 = -INFINITY, m1 = -INFINITY;
  const float *q0 = score + uint32_t(lane) * kAScoreKeyStride + 4 * h0;
  const float *q1 = score + uint32_t(lane) * kAScoreKeyStride + 4 * h1;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s0[i] = sv[i] ? q0[i] : -INFINITY;
    s1[i] = sv[i] ? q1[i] : -INFINITY;
    m0 = fmaxf(m0, s0[i]);
    m1 = fmaxf(m1, s1[i]);
  }
  m0 = warp_max(m0);
  m1 = warp_max(m1);
  const float mc0 = __fmul_rn(m0, c), mc1 = __fmul_rn(m1, c);
  float l0 = 0.f, l1 = 0.f;
  float p0[4], p1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p0[i] = 0.f;
    p1[i] = 0.f;
    if (s0[i] != -INFINITY)
      p0[i] = a4_exp2(__fsub_rn(__fmul_rn(s0[i], c), mc0));
    if (s1[i] != -INFINITY)
      p1[i] = a4_exp2(__fsub_rn(__fmul_rn(s1[i], c), mc1));
    l0 += p0[i];
    l1 += p1[i];
  }
  const uint32_t b0 = e4m3x2_from_f32(p0[0], p0[1]) | (e4m3x2_from_f32(p0[2], p0[3]) << 16);
  const uint32_t b1 = e4m3x2_from_f32(p1[0], p1[1]) | (e4m3x2_from_f32(p1[2], p1[3]) << 16);
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, o);
    l1 += __shfl_xor_sync(0xffffffffu, l1, o);
  }
  {
    // lane's keys 4 c .. 4 c + 3 (c = lane & 7) of key group lane >> 3: keys 0, 1 go to the first
    // HMMA's image (half 0), keys 2, 3 to the second (half 1); within a chunk, registers 0 / 1 hold
    // k < 16 (c < 4), 2 / 3 hold k >= 16
    const uint32_t chunk = p16_s + uint32_t(lane >> 3) * 1024u +
                           uint32_t(h0 * 4 + (lane & 3)) * 16u + uint32_t((lane >> 2) & 1) * 8u;
    // heads h0 / h1 are the adjacent words chunk / chunk + 4: one 8-B store per half
    sts_64(chunk, make_uint2(f16x2_from_e4m3x2(b0), f16x2_from_e4m3x2(b1)));
    sts_64(chunk + 512u, make_uint2(f16x2_from_e4m3x2(b0 >> 16), f16x2_from_e4m3x2(b1 >> 16)));
  }
  // The two heads' 1 / l and LSE on lanes 0 (h0) and 1 (h1): the xor-butterfly sums and the maxima
  // are the same bits in every lane, so each lane evaluates one head's log2f / reciprocal (the same
  // functions of the same values) instead of lane 0 evaluating both.
  if (lane < 2) {
    const float l = lane ? l1 : l0, mc = lane ? mc1 : mc0;
    const int h = lane ? h1 : h0;
    const bool live = l >= 0.5f;
    stat_s[h] = live ? __frcp_rn(l) : 0.f;
    stat_s[kAStatLse + h] = live ? __fadd_rn(mc, log2f(l)) : -INFINITY;
  }
}

// O records of groups g0 .. g0 + 6: lane = (token lane / 4, record lane % 4) of the group
// (arena::orec_off; the group stride inside a token's block is 4 records).
constexpr size_t kORecGroupStride = 4 * 16;
__device__ __forceinline__ void o_rec_issue(const uint8_t *arena, int g0, bool seventh, int lane,
                                            uint64_t (&lo)[7], uint64_t (&hi)[7]) {
  const uint8_t *rb = arena + arena::orec_off(0, lane >> 2, lane & 3);
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    lo[i] = 0;
    hi[i] = 0;
    if (i < 6 || seventh)
      ld_rec_gpu(rb + size_t(g0 + i) * kORecGroupStride, lo[i], hi[i]);
  }
}
__device__ __forceinline__ void o_operands_rec(const uint8_t *arena, uint32_t epoch, int g0,
                                               bool seventh, int lane, uint64_t (&lo)[7],
                                               uint64_t (&hi)[7], uint32_t (&b0)[7],
                                               uint32_t (&b1)[7], float (&sb_lo)[7],
                                               float (&sb_hi)[7]) {
  const uint8_t *rb = arena + arena::orec_off(0, lane >> 2, lane & 3);
  bool all = true;
#pragma unroll
  for (int i = 0; i < 7; ++i)
    if (i < 6 || seventh)
      all = all && uint32_t(hi[i] >> 32) == epoch;
  const bool gate = (lane & 3) == 0;
  if (!__all_sync(0xffffffffu, all))
    while (__any_sync(0xffffffffu, gate && uint32_t(hi[0] >> 32) != epoch)) {
      if (gate && uint32_t(hi[0] >> 32) != epoch)
        ld_rec_gpu(rb + size_t(g0) * kORecGroupStride, lo[0], hi[0]);
    }
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if ((i < 6 || seventh) && uint32_t(hi[i] >> 32) != epoch)
        miss |= 1u << i;
    if (!miss)
      break;
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if ((miss >> i) & 1u)
        ld_rec_gpu(rb + size_t(g0 + i) * kORecGroupStride, lo[i], hi[i]);
  }
  const int src = 8 * (lane & 3);
#pragma unroll
  for (int i = 0; i < 7; ++i)
    if (i < 6 || seventh) {
      b0[i] = uint32_t(lo[i]);
      b1[i] = uint32_t(lo[i] >> 32);
      const uint32_t s = uint32_t(hi[i]);
      sb_lo[i] = __uint_as_float(__shfl_sync(0xffffffffu, s, src) << 16);
      sb_hi[i] = __uint_as_float(__shfl_sync(0xffffffffu, s, src + 4) << 16);
    }
}

} // namespace attn
} // namespace m3ia

#include "ia_attn_dcp8.cuh"
