// Attention persistent mega-kernel (ranks 1..15): OP bodies.
// CTA roles: PROJ 0..147 (H=9) / 0..133 (H=8), 16-row pages and FP32 tile partials |
//            RESID 8H+8..8H+71, then PROJ | QKFIN: last PROJ arrival per head (fold+norm) |
//            ATTN 0..127 | COMBINE 0..8H-1 | OPROJ consumers 0..147 plus producer tails 148..151 |
//            OWNER 0..111 (8 tokens x 14 groups) | GATHER quarters 112..127 and 136..151
//            (standalone only).
// Attention math: ATTN = P8 without rebias, per-slice BF16 normalized outputs
// + FP32 log2 LSE (arena kAttnPart bf16 / kAttnStats (lse, l)), COMBINE = FP32 LSE
// merge -> one BF16 -> Qmx; the layer boundary is the BF16 attn_out (m3_collective.cuh
// owner/gather).
#pragma once
#include "m3_collective.cuh"
#include "m3_mma.cuh"
#include "m3_proj.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace attn {

// ---------------------------------------------------------------------------------------------------
// CTA sets (H = heads of this rank)
// ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ int proj_ctas(int H) { return 64 + 14 * (H - 3); } // 148 / 134
__device__ __forceinline__ int resid_base(int H) { return 8 * H + 8; }        // 64 sliced NORM CTAs
constexpr int kAttnCtas = 128; // 8 tokens x 16 splits
constexpr int kSplits = 16;
constexpr int kKeysPerSplit = 128; // 8 blocks x 16
constexpr int kBlocksPerSplit = 8;
constexpr int kGatherBase = 120;
constexpr int kGather2Base = 144;
constexpr int kGather3Base = 112;
constexpr int kGather4Base = 136;
static_assert(kGatherBase + kQ <= kGather4Base && kGather4Base + kQ <= kGather2Base &&
                  kGather2Base + kQ <= kGrid && kGather3Base + kQ <= kGatherBase,
              "four disjoint gather cohorts fit the 152-CTA grid");

// ---------------------------------------------------------------------------------------------------
// Scratch layouts
// ---------------------------------------------------------------------------------------------------
// ATTN phase
constexpr uint32_t kAQ8Off = 0;         // e4m3 A fragments [8 groups][512 B] = 4 KiB
constexpr uint32_t kAIdsOff = 4096;     // i32 [8] block ids + i32 misc
constexpr uint32_t kAScoreOff = 4224;   // f32 score region: 16 rows x kAScoreStride
constexpr uint32_t kAScoreStride = 132; // score-region row pitch: 128 values + 4 pad
// Production transposes the same 2048 logical scores to [32 key quads][65]:
// (head,key) -> [key/4][4*head + key%4]. The one-word row pad makes both the QK
// writers and the per-head softmax readers permutations of the 32 banks. 32*65
// floats (8320 B) fits inside the score region's 16*132 floats (8448 B).
constexpr uint32_t kAScoreKeyStride = 65;
static_assert(32 * kAScoreKeyStride <= 16 * kAScoreStride,
              "key-major score image fits the score region");
constexpr uint32_t kAP8Stride = 144; // 128 + 16 pad bytes
// Production P8 pair image inside the same region: row h & 7 holds 32 8-byte word pairs (word
// `lane` holds heads h and h + 8 adjacently, 256 payload bytes) at a 288-byte pitch (72 words = 8
// banks mod 32), so the PV pair loads are half-warp bank-clean. 8 x 288 = 2304 bytes = the exact
// P8 region.
constexpr uint32_t kAP8PairStride = 288;
constexpr uint32_t kAP8Off = kAScoreOff + 16 * kAScoreStride * 4; // e4m3 [16][144] = 2304 B
static_assert(8 * kAP8PairStride <= 16 * kAP8Stride, "P8 pair image fits the P8 region");
constexpr uint32_t kAStatsOff =
    kAP8Off + 16 * kAP8Stride; // f32 [16] per-head inv_l = RN(1/l_s) (0 for a dead
                               // slice) for the PV epilogue; 128 B reserved
constexpr uint32_t kAVtOff = (kAStatsOff + 128 + 127) & ~127u; // e4m3 V^T [192 dims][144] = 27648 B
constexpr uint32_t kAVtStride = 144;
constexpr uint32_t kAPartOff =
    kAVtOff + 192 * kAVtStride; // f32 [16 heads][192] = 12 KiB (publish slab)
constexpr uint32_t kAEnd = kAPartOff + 16 * 192 * 4;
static_assert(kAEnd <= kOpScratchBytes, "attention scratch fits");
// KV gathered as 8 whole-block panels per split: panel b = 16 rows x 256 B contiguous (one 4 KiB
// bulk copy from the cache), panel stride 4096 + 16 so consecutive panels start 4 banks apart. Key
// slot k holds block (k & 7), row (k >> 3): every QK B tile / PV ldmatrix phase then touches 8
// different panels -> conflict-free without a row pad.
constexpr uint32_t kKvPanelStride = kBlockTokens * kD + 16; // 4112
static_assert(kBlocksPerSplit * kKvPanelStride <= kRingSlotBytes,
              "8 KV block panels fit one ring slot");

// OPROJ phase
constexpr uint32_t kOActOff = 0; // e4m3 [8][K+16]
constexpr uint32_t kOScaleOff = 8 * (1728 + 16); // u8 [54][8]      (13952)
constexpr uint32_t kOFoldOff = (kOScaleOff + 54 * 8 + 127) & ~127u;
constexpr int kOprojFoldPitch = 68; // production: bank-clean padded row pitch
constexpr uint32_t kORowsOff = kOFoldOff + kConsumerWarps * kQ * kOprojFoldPitch * 4;
static_assert(kORowsOff + kQ * 64 * 4 <= kOpScratchBytes, "oproj scratch fits");


// ---------------------------------------------------------------------------------------------------
// PROJ over 148 (H=9) or 134 (H=8) CTAs, page p = tile * 7 + kslice:
// CTAs 0..63 stream 3 or 4 paired pages, remaining valid CTAs stream 4. Every CTA publishes FP32
// tile partials to arena kQkPart [tile][slot][tok][16] (slot 0 = the contributor owning the tile's
// kslice 0; each tile has 2 or 3 contributors) and adds one arrival on its head's counter kCntHead
// + head.
// ---------------------------------------------------------------------------------------------------
constexpr int kQkGroups = kProjPageK / 32; // 32 K-groups per page
__device__ __forceinline__ int qk_head_of_cta(int cta) {
  return cta < 64 ? (cta >> 4) : 4 + (cta - 64) / 14;
}
__device__ __forceinline__ int qk_head_base(int h) { return h < 4 ? 16 * h : 64 + 14 * (h - 4); }
__device__ __forceinline__ int qk_pair_begin(int h, int local_cta) {
  return h < 4 ? (local_cta * 7) / 2 : 4 * local_cta;
}
__device__ __forceinline__ int qk_pair_end(int h, int local_cta) {
  return h < 4 ? ((local_cta + 1) * 7) / 2 : 4 * (local_cta + 1);
}
__device__ __forceinline__ int qk_pair_first_cta(int h, int pair) {
  return h < 4 ? 2 * pair : (7 * pair) / 4;
}
__device__ __forceinline__ int qk_pair_slot(int h, int local_cta, int pair) {
  return local_cta - qk_pair_first_cta(h, pair);
}
// Equal-K pages from adjacent tiles are one ring item. Heads 0..3 split every seven-item tile pair
// across two CTAs; heads 4..H use four items per CTA, so a pair has two or three contributors.
__device__ __forceinline__ int qk_tile_slots(int t) {
  const int h = t >> 4;
  if (h < 4)
    return 2;
  const int pair = (t & 15) >> 1;
  return (7 * pair + 6) / 4 - (7 * pair) / 4 + 1;
}
__device__ __forceinline__ uint32_t qk_head_arrivals(int h) { return h < 4 ? 16u : 14u; }

// Two non-contiguous 16-row pages with the same K slice fill one 0x8400 ring slot. This keeps
// 3--4 full items (101--135 KiB) resident while enabling B-fragment reuse in the consumer.
__device__ __forceinline__ void produce_qk_pages(Producer &prod, const uint8_t *qk_pages, int cta) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
#pragma unroll 1
  for (int item = begin; item < end; ++item) {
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
      bulk_g2s_hint(dst, qk_pages + size_t(page0) * kQkPageBytes, kQkPageBytes, full, prod.policy);
      bulk_g2s_hint(dst + kQkPageBytes, qk_pages + size_t(page1) * kQkPageBytes, kQkPageBytes, full,
                    prod.policy);
    } else if ((prod.ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++prod.item;
  }
}

// One equal-K pair step: load the activation fragment and its scale once, then apply it to two
// independent 16-row weight tiles. Weight fragments/scales and FP32 accumulation remain unchanged.
__device__ __forceinline__ void qk_mx_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off,
                                            int g, uint32_t act_s, uint32_t act_stride,
                                            uint32_t scl_s, int act_group, int lane,
                                            float (&run0)[4], float (&run1)[4]) {
  const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
  const uint4 a0 = lds_128(page0_s + off), a1 = lds_128(page1_s + off);
  uint32_t b0, b1;
  act_frag(act_s, act_stride, uint32_t(act_group) * 32u, lane, b0, b1);
  float sa0_lo, sa0_hi, sa1_lo, sa1_hi, sb_lo, sb_hi;
  wt_scale_pair(page0_s, scale_off, g, lane, sa0_lo, sa0_hi);
  wt_scale_pair(page1_s, scale_off, g, lane, sa1_lo, sa1_hi);
  act_scale_pair(scl_s, act_group, lane, sb_lo, sb_hi);
  float d0[4], d1[4];
  qmma_zero(d0, a0, b0, b1);
  qmma_zero(d1, a1, b0, b1);
  ia_scaled_accumulate_pair(run0[0], run0[2], d0[0], d0[2], sa0_lo, sa0_hi, sb_lo);
  ia_scaled_accumulate_pair(run0[1], run0[3], d0[1], d0[3], sa0_lo, sa0_hi, sb_hi);
  ia_scaled_accumulate_pair(run1[0], run1[2], d1[0], d1[2], sa1_lo, sa1_hi, sb_lo);
  ia_scaled_accumulate_pair(run1[1], run1[3], d1[1], d1[3], sa1_lo, sa1_hi, sb_hi);
}


// Pad the token-row pitch by four floats: the four token subgroups in a
// store_partial warp then use disjoint sets of eight shared-memory banks.
constexpr int kQkFold2Pitch = 36;
constexpr int kQkFold4Pitch = 68;
// Dual-tile CTAs retain both contiguous K partials until exit, then publish
// their original 32 logical rows with one barrier pair.
__device__ __forceinline__ void qk_flush2(uint8_t *smem, uint8_t *arena, int tile0, int slot0,
                                          int tile1, int slot1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  store_partial(fold, kQkFold2Pitch, warp, 0, lane, run0);
  store_partial(fold, kQkFold2Pitch, warp, 1, lane, run1);
  consumer_sync();
  const int tok = tid >> 5, row = tid & 31;
  const int tile = row < 16 ? tile0 : tile1;
  const int slot = row < 16 ? slot0 : slot1;
  float *dst =
      reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
  dst[tok * 16 + (row & 15)] = fold_partials(fold, kQkFold2Pitch, tok, row);
  consumer_sync();
}

// A four-item CTA can straddle two adjacent tile pairs.  Its first pair's warp slabs remain live in
// the otherwise-dead upper half of projection scratch while the second pair computes, so all four
// tiles can be folded and published with one barrier pair instead of two.
static_assert(proj::kFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 <= kOpScratchBytes,
              "four-tile projection fold fits op scratch");
__device__ __forceinline__ void qk_flush4(uint8_t *smem, uint8_t *arena, int h, int lc, int pair0,
                                          int pair1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  store_partial(fold, kQkFold4Pitch, warp, 2, lane, run0);
  store_partial(fold, kQkFold4Pitch, warp, 3, lane, run1);
  consumer_sync();
  {
    // Each thread retains its two original outputs (tokens tok and tok+4).
    // Pair their independent ordered FP32 folds; publication still follows
    // the same full-consumer retirement barrier and head release-arrival.
    const int tok = tid >> 6, row = tid & 63;
    const int pair = row < 32 ? pair0 : pair1;
    const int rel = row & 31;
    const int tile = 16 * h + 2 * pair + (rel >> 4);
    const int slot = qk_pair_slot(h, lc, pair);
    float *dst =
        reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const size_t base = (size_t(w) * kQ + tok) * kQkFold4Pitch + row;
      ia_add_pair(s0, s1, fold[base], fold[base + 4 * kQkFold4Pitch]);
    }
    dst[tok * 16 + (rel & 15)] = s0;
    dst[(tok + 4) * 16 + (rel & 15)] = s1;
  }
  consumer_sync();
}

// Arrive on this head's completion counter and return the head id from the CTA that contributes the
// last partial of the epoch.  The acquire part of the RMW observes the release sequence from every
// earlier contributor, so that CTA may consume all head partials without a second counter poll.
__device__ __forceinline__ int qk_arrive_last(uint8_t *smem, uint8_t *arena, int h, uint32_t epoch,
                                              int tid) {
  int *last = reinterpret_cast<int *>(smem + proj::kRedOff);
  if (tid == 0) {
    uint32_t old;
    uint32_t *word = Counter::at(arena, kCntHead + h).word;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(word) : "memory");
    *last = old + 1u == qk_head_arrivals(h) * epoch ? h : -1;
  }
  consumer_sync();
  return *last;
}

__device__ __forceinline__ int op_proj(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                       uint8_t *arena, uint32_t xq_bar, uint32_t epoch, int cta,
                                       int tid, int lane, int warp) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  const int nitems = end - begin;
  const int ks0 = begin % kProjPages;
  const int first = min(nitems, kProjPages - ks0);
  const int second = nitems - first;
  const uint32_t act_stride = uint32_t(nitems * kProjPageK + 16);
  // Stage only this CTA's three or four K slices. Wrapped ranges use a second contiguous copy; the
  // acquired current-invocation Xq writes are explicitly ordered into the async proxy before the
  // bulk reads.
  if (tid == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    constexpr uint32_t kScaleBytesPerSlice = kQkGroups * kQ;
    const uint32_t bytes = uint32_t(nitems) * (uint32_t(kQ * kProjPageK) + kScaleBytesPerSlice);
    mbar_arrive_expect_tx(xq_bar, bytes);
#pragma unroll
    for (int r = 0; r < kQ; ++r) {
      const uint32_t dst = smem_u32(smem + proj::kActOff) + uint32_t(r) * act_stride;
      const uint8_t *src = arena + arena::kXqAttn + size_t(r) * kH;
      bulk_g2s(dst, src + ks0 * kProjPageK, uint32_t(first * kProjPageK), xq_bar);
      if (second)
        bulk_g2s(dst + uint32_t(first * kProjPageK), src, uint32_t(second * kProjPageK), xq_bar);
    }
    const uint32_t sdst = smem_u32(smem + proj::kActScaleOff);
    bulk_g2s(sdst, arena + arena::kXqAttnScales + uint32_t(ks0) * kScaleBytesPerSlice,
             uint32_t(first) * kScaleBytesPerSlice, xq_bar);
    if (second)
      bulk_g2s(sdst + uint32_t(first) * kScaleBytesPerSlice, arena + arena::kXqAttnScales,
               uint32_t(second) * kScaleBytesPerSlice, xq_bar);
  }
  mbar_wait(xq_bar, 0);
  const uint32_t act_s = smem_u32(smem + proj::kActOff);
  const uint32_t scl_s = smem_u32(smem + proj::kActScaleOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, kQkGroups);
  const int first_pair = begin / kProjPages;
  int cur_pair = first_pair;
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int item = begin; item < end; ++item) {
    const int pair = item / kProjPages;
    if (pair != cur_pair) {
      float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
      store_partial(fold, kQkFold4Pitch, warp, 0, lane, run0);
      store_partial(fold, kQkFold4Pitch, warp, 1, lane, run1);
      run0[0] = run0[1] = run0[2] = run0[3] = 0.f;
      run1[0] = run1[1] = run1[2] = run1[3] = 0.f;
      cur_pair = pair;
    }
    const uint32_t slot_s = cons.acquire();
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const int g = warp * 4 + g4;
      qk_mx_step2(slot_s, slot_s + kQkPageBytes, kScaleOff, g, act_s, act_stride, scl_s,
                  (item - begin) * kQkGroups + g, lane, run0, run1);
    }
    cons.release(lane);
  }
  if (cur_pair != first_pair) {
    qk_flush4(smem, arena, h, lc, first_pair, cur_pair, tid, lane, warp, run0, run1);
  } else {
    const int tile0 = 16 * h + 2 * cur_pair;
    const int slot = qk_pair_slot(h, lc, cur_pair);
    qk_flush2(smem, arena, tile0, slot, tile0 + 1, slot, tid, lane, warp, run0, run1);
  }
  return qk_arrive_last(smem, arena, h, epoch, tid);
}

// ---------------------------------------------------------------------------------------------------
// QKFIN on each head's last-arriving PROJ CTA: waits for the head's own PROJ partials (kCntHead + h
// reaching 16 or 14 arrivals), folds the head's 16 tiles in K order, BF16 round, torch-order norm
// statistics, norm/RoPE/E4M3. Q -> arena kQ8 in m16n8k32 A-fragment order; K -> public cache rows
// P..P+7. Gamma and the 8 tokens' rope rows are prefetched into smem before the wait.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kQ * 16 * 4; // bf16 [8 tok][256]
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;  // f32 [8 tok][64] (cos | sin)
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4; // bf16 [256]
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");

// Reproduce torch's D=256 BF16 sum-of-squares order directly from the eight values owned by each
// lane. Torch lane l consumes float4 vectors l and l+32; those live in projection lanes l/2 and
// 16+l/2 respectively. Keeping the rounded projection values in registers avoids a 4 KiB smem
// round trip while preserving the distinct BW=32 (Q) and BW=64 (K) reduction associations.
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
    as[i] = __fadd_rn(0.f, __fmul_rn(av[i], av[i]));
    bs[i] = __fadd_rn(0.f, __fmul_rn(bv[i], bv[i]));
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

__device__ __forceinline__ void op_qkfin(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                         uint32_t epoch, int cta, int h, int tid, int lane,
                                         int warp) {
  const int H = a.heads;
  const bool is_k = (h == H);
  // prefetch gamma + rope rows into smem while the projection stragglers finish
  __nv_bfloat16 *gamma_s = reinterpret_cast<__nv_bfloat16 *>(smem + kQfGammaOff);
  {
    const __nv_bfloat16 *gamma = is_k ? a.k_gamma : a.q_gamma;
    if (tid < kD / 8)
      reinterpret_cast<uint4 *>(gamma_s)[tid] = reinterpret_cast<const uint4 *>(gamma)[tid];
    float *rope_s = reinterpret_cast<float *>(smem + kQfRopeOff);
    if (tid < 128) {
      const int t = tid >> 4, i = tid & 15;
      reinterpret_cast<uint4 *>(rope_s + t * kR)[i] =
          reinterpret_cast<const uint4 *>(a.rope + a.positions[t] * kR)[i];
    }
  }
  consumer_sync();
  // thread -> (tok = tid>>5, dims d = lane*8 .. +8): fold the 2..3 tile partials in K order,
  // then retain the logical BF16 projection boundary in registers.
  const int tok = warp, r0 = (lane & 1) * 8;
  const int ti = 16 * h + (lane >> 1);
  uint4 raw;
  {
    const float *part = reinterpret_cast<const float *>(arena + arena::kQkPart) +
                        (size_t(ti) * 3) * (kQ * 16) + tok * 16 + r0;
    float4 v0 = reinterpret_cast<const float4 *>(part)[0];
    float4 v1 = reinterpret_cast<const float4 *>(part)[1];
    const int slots = qk_tile_slots(ti);
#pragma unroll
    for (int s = 1; s < 3; ++s) {
      if (s < slots) {
        const float4 w0 = reinterpret_cast<const float4 *>(part + s * kQ * 16)[0];
        const float4 w1 = reinterpret_cast<const float4 *>(part + s * kQ * 16)[1];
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
  // statistics in torch's order: the reference normalizes q as [8, H, 256] (32-lane reduce rows)
  // and k as [8, 1, 256] (8 outputs -> 64-lane rows); both D = 256
  static_assert(torch_reduce_bw(kQ * 8, kD) == 32 && torch_reduce_bw(kQ * 9, kD) == 32 &&
                    torch_reduce_bw(kQ, kD) == 64,
                "qk norm layouts");
  const float mean = qk_torch_mean(raw, is_k, lane);
  const float rs = gemma_rs_mean(
      mean, kRmsNormEps); // eps = rms_norm_eps (fixed model constant, no public input)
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
  // RoPE on dims [0,32) paired with [32,64): lanes 0..3 hold a (dims 0..31), lanes 4..7 hold b
  // (32..63).
  const float *rope_s = reinterpret_cast<const float *>(smem + kQfRopeOff) + tok * kR;
  if (lane < 8) {
    const bool lo = lane < 4;
    const int partner = lo ? lane + 4 : lane - 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const int d = (lo ? lane : lane - 4) * 8 + i; // 0..31
      const float c = rope_s[d], s = rope_s[32 + d];
      float oa, ob;
      if (lo) {
        rope_pair(n[i], other, c, s, oa, ob);
        v[i] = oa;
      } else {
        rope_pair(other, n[i], c, s, oa, ob);
        v[i] = ob;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = n[i];
  }
  // Q8 = E4M3(Qr), K8 = E4M3(Kr) straight from the BF16 rotated values (q_scale =
  // k_scale = 1.0, no division).
  const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) | (e4m3x2_from_f32(v[2], v[3]) << 16);
  const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) | (e4m3x2_from_f32(v[6], v[7]) << 16);
  if (is_k) {
    // public cache row P + tok, dims lane*8..
    uint8_t *row_c = a.cache + (size_t(past_of(a)) + tok) * kD + lane * 8;
    *reinterpret_cast<uint2 *>(row_c) = make_uint2(qlo, qhi);
  } else {
    // fragment order: head h = row rr, dims d: group d/32 = lane/4, kk = d%32 = (lane&3)*8 + i.
    // Bytes i = 0..3 and 4..7 are frag-consecutive -> two u32 stores.
    uint8_t *q = arena + arena::kQ8 + size_t(tok) * 4096 + (lane >> 2) * kFragBytes;
    const int k0 = (lane & 3) * 8;
    *reinterpret_cast<uint32_t *>(q + frag_byte(h, k0)) = qlo;
    *reinterpret_cast<uint32_t *>(q + frag_byte(h, k0 + 4)) = qhi;
  }
  consumer_sync();
  // The K head's ordinary global cache stores feed cp.async.bulk cache-panel reads in ATTN.
  // Publish those generic-proxy writes to the async proxy before the release counter; the
  // aggregate QK-ready acquire then carries this ordering to every panel issuer.
  if (is_k && tid == 0)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  Counter::at(arena, kCntQkReady).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// ATTN: token t = cta/16, split s = cta%16 (blocks 8s..8s+7). Producer side.
// ---------------------------------------------------------------------------------------------------
struct SplitInfo {
  int tok, split, vis_blocks; // vis_blocks = (P+t)/16 + 1
  bool sparse;
};

// Explicit SFU operations only at the permitted ATTN approximation points.
// Public-byte encoders, projection rounding and FP32 reductions are unchanged.
__device__ __forceinline__ float a4_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ SplitInfo split_info(const MegaArgs &a, int cta) {
  SplitInfo s;
  s.tok = cta >> 4;
  s.split = cta & 15;
  s.vis_blocks = (past_of(a) + s.tok) / kBlockTokens + 1;
  s.sparse = s.vis_blocks > kTopK;
  return s;
}

// Value-free L2 warm of this call's visible KV prefix, issued only on sparse rows and only by
// producer lanes that never poll an LL record, after the same producer_sync the pollers pass:
// the score-dependent middle-slot panel copies then read L2 instead of HBM when the ids land.
// Reads nothing but cache rows [0, past+kQ) of the current call's state (rows the panel copies
// themselves may read), in the panel copies' own eviction class (prod.policy = evict_first), so
// no page's class is raised. Tail-first 16 KiB chunks (the readable prefix is 256 B aligned),
// striped cta + kAttnCtas*j over the 128 ATTN CTAs, capped at 16 chunks (256 KiB) per CTA =
// <= 32 MiB per rank. Prefixes that fit retain this placement; larger prefixes use the helper-CTA
// full-prefix placement in attn_kernel.cu instead of warming only their newest 32 MiB. Issue-to-
// drain is far shorter than the shortest sparse LL wait, so no warm op is in flight when the
// panel copies issue; a prefetch is a hint with no destination, completion or publication.
constexpr uint32_t kKvWarmChunk = 4 * kBlockTokens * kD; // 4 KV blocks (16 KiB)
constexpr uint32_t kKvWarmMaxChunks = 16;                // <= 256 KiB per ATTN CTA
constexpr size_t kKvWarmCoverageBytes =
    size_t(kAttnCtas) * kKvWarmMaxChunks * kKvWarmChunk; // 32 MiB per rank
__device__ __forceinline__ bool kv_l2_warm_uses_helpers(const MegaArgs &a) {
  return size_t(past_of(a) + kQ) * kD > kKvWarmCoverageBytes;
}
__device__ __forceinline__ void kv_l2_warm(const MegaArgs &a, int cta, int part, uint64_t policy) {
  if (kv_l2_warm_uses_helpers(a))
    return;
  const size_t bytes =
      size_t(past_of(a) + kQ) * kD; // readable prefix; the partial oldest chunk is skipped
  const uint32_t nall = uint32_t(bytes / kKvWarmChunk);
  uint32_t per = (nall + uint32_t(kAttnCtas) - 1) / uint32_t(kAttnCtas);
  if (per > kKvWarmMaxChunks)
    per = kKvWarmMaxChunks;
#pragma unroll 1
  for (uint32_t j = uint32_t(part); j < per; j += 4) { // part = pwarp: 4 issuing lanes per CTA
    const uint32_t g = uint32_t(cta) + uint32_t(kAttnCtas) * j;
    if (g >= nall)
      break;
    prefetch_l2_bulk_hint(a.cache + bytes - size_t(g + 1) * kKvWarmChunk, kKvWarmChunk, policy);
  }
}

// Producer warps: (1) warp 0 lane 0 waits qk_ready and publishes the acquire to the consumers
// through barrier 4 so they can stage this token's Q8 fragments while the TopK ids are still in
// flight from rank 0; (2) warp 0 lanes 0..3 fetch this split's block ids (LL records for sparse
// tokens, arange for dense) into smem ids_s[8] and publish them to the other producer warps (bar 2)
// and to consumers (bar 3); (3) gather the 128 KV rows as 8 whole-block panels into ONE ring item:
// threads 0..7 issue one 4 KiB bulk copy per fully-visible block (16 consecutive cache rows are
// contiguous); blocks that are invalid (dense padding) or contain rows past P+7 fall back to 16
// clamped per-row copies on threads 32..127, so the byte set read stays inside rows <= P+7 (always
// valid e4m3). Total tx is 8 x 4096 B for any ids.
__device__ __forceinline__ void produce_attn(const MegaArgs &a, Producer &prod, uint8_t *arena,
                                             uint32_t epoch, int cta, int32_t *ids_s) {
  const SplitInfo si = split_info(a, cta);
  const int ptid = prod.ptid, pwarp = ptid >> 5;
  if (pwarp == 0 && (ptid & 31) == 0) {
    // QKFIN publishes q8 and the current cache rows before this call's splits may read them.
    Counter::at(arena, kCntQkReady).spin(uint32_t(a.heads + 1) * epoch);
  }
  producer_sync(); // qk_ready acquire visible to all producers
  asm volatile("barrier.cta.arrive 4, %0;" ::"n"(kBlock)
               : "memory"); // consumers may stage Q8 (bar.sync 4)
  if (si.split * kBlocksPerSplit >= si.vis_blocks) {
    // Empty dense slice: preserve the logical KV item number used by OPROJ,
    // but issue no copy and create no ring ownership for this unused item.
    // QK-ready/barrier 4 still retires all readers of the arena's QK alias.
    ++prod.item;
    return;
  }
  // Production: the ring-slot empty wait and the aggregate 32 KiB expect-tx precede the per-record
  // id waits, so each of the 8 KV block panels issues its one 4 KiB bulk copy (or its 16 clamped
  // row copies) the moment its own id record lands -- for long rows that is per streamed TopK
  // quarter, instead of after all eight records plus two producer barriers. The byte set per panel,
  // the row clamps and the 32 KiB expect-tx total are unchanged; the full mbarrier still completes
  // only when every panel byte has landed, and ids_s reaches the consumers through the unchanged
  // producer_sync + barrier-3 handoff (the copies are async and consumed only after the same
  // full-mbarrier wait). Forced-slot prologue: TOPK selection (force_plan + stable ascending
  // publication) fixes every forced block's output slot from public scalars alone whenever the
  // forced set is not overfull: a sparse row selects exactly kTopK ids, slots [0, nb) hold blocks
  // 0..nb-1 and slots [kTopK-(C-ne), kTopK) hold blocks ne..C-1 (nb/ne replicate TOPK's force_plan
  // clamps on this token's count C = vis_blocks). Those slots' ids and panels do not depend on any
  // score, so their copies issue right after the same empty-wait/expect-tx setup and their record
  // polls are skipped -- the record values are provably the plan ids. Middle slots and the overfull
  // (select_forced) case keep the unchanged per-record waits; fb = fe = 0 leaves every slot on that
  // path. Byte sets, the 32 KiB tx total, every mbarrier arrival, and the id values handed to
  // consumers are unchanged.
  const uint32_t item = prod.item;
  const uint32_t slot = item & (kRingSlots - 1);
  const uint32_t full = prod.ring.full_s + slot * 8;
  const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
  const int max_row = past_of(a) + kQ - 1; // rows beyond the appended window are not readable
  int fs_nb = 0, fs_lo = kTopK;            // forced-slot plan: default = nothing forced
  if (si.sparse) {
    const int C = si.vis_blocks; // == TOPK's per-token candidate count
    const int nb = min(max(a.idx_force_begin, 0), C);
    int ne = max(C - max(a.idx_force_end, 0), 0);
    if (ne < nb)
      ne = nb;
    if (C - (ne - nb) <= kTopK) {
      fs_nb = nb;
      fs_lo = kTopK - (C - ne);
    } // not overfull: mapping exact
  }
  mbar_wait(prod.ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
  if (ptid == 0)
    mbar_arrive_expect_tx(full, uint32_t(kBlocksPerSplit) * kBlockTokens * kD);
  else if ((ptid & 31) == 0)
    mbar_arrive(full);
  const bool ll2 = si.sparse && si.vis_blocks >= kLLSplitMinBlocks;
  const auto copy_panel = [&](int p, int blk) {
    // Same sixteen source rows as the clamped row-by-row path, grouped
    // into one contiguous prefix copy and repeated copies of its last row.
    // A padding ID names block zero for the copy (the score stays masked).
    const int row0 = min((blk < 0 ? 0 : blk) * kBlockTokens, max_row);
    const int rows = min(kBlockTokens, max_row - row0 + 1);
    bulk_g2s_hint(dst0 + uint32_t(p) * kKvPanelStride, a.cache + size_t(row0) * kD,
                  uint32_t(rows) * kD, full, prod.policy);
#pragma unroll 1
    for (int r = rows; r < kBlockTokens; ++r) {
      bulk_g2s_hint(dst0 + uint32_t(p) * kKvPanelStride + uint32_t(r) * kD,
                    a.cache + size_t(max_row) * kD, kD, full, prod.policy);
    }
  };
  if (ll2) {
    // All four warp leaders have contributed the full-barrier arrival (warp
    // 0 lane 0 also installed the aggregate tx count). Publish that setup
    // before any warp issues a panel copy, then give each warp two panels.
    producer_sync();
    const int lane = ptid & 31;
    if (lane < 2) {
      const int p = 2 * pwarp + lane;
      const int pg = si.split * kBlocksPerSplit + p;
      if (pg < fs_nb || pg >= fs_lo) { // forced slot: id fixed by the plan
        const int blk = pg < fs_nb ? pg : si.vis_blocks - (kTopK - pg);
        ids_s[p] = blk;
        copy_panel(p, blk);
      } else {
        uint32_t w0, w1, w2;
        wait_rec(arena + arena::ll2_off(si.tok, pg), epoch, w0, w1, w2);
        ids_s[p] = int(w0);
        copy_panel(p, int(w0));
      }
    } else if (lane == 2) {
      kv_l2_warm(a, cta, pwarp, prod.policy); // ll2 rows are always sparse
    }
  } else {
    // Packed-four LL records and each warp's two panels are independent. Order warp 0's
    // aggregate expect-tx and all four warp-leader arrivals before issuing, then
    // let one lane in each producer warp poll its packed record and launch two panels.
    // Adjacent warp pairs intentionally read the same atomic record; this preserves four-way
    // panel issue parallelism while rank 0 publishes half as many system-scope records.
    producer_sync();
    const int lane = ptid & 31;
    if (lane == 0) {
      int id0, id1;
      const int pair = pwarp;
      const int b = si.split * kBlocksPerSplit + 2 * pair;
      if (si.sparse) {
        const bool f0 = b < fs_nb || b >= fs_lo; // forced slots of this pair (ids fixed)
        const bool f1 = b + 1 < fs_nb || b + 1 >= fs_lo;
        if (f0) {
          id0 = b < fs_nb ? b : si.vis_blocks - (kTopK - b);
          copy_panel(2 * pair, id0);
        }
        if (f1) {
          id1 = b + 1 < fs_nb ? b + 1 : si.vis_blocks - (kTopK - (b + 1));
          copy_panel(2 * pair + 1, id1);
        }
        if (!f0 || !f1) {
          uint32_t w0, w1, w2;
          wait_rec(arena + arena::ll4_off(si.tok, si.split * 2 + (pair >> 1)), epoch, w0, w1, w2);
          const uint32_t packed = (pair & 1) ? w1 : w0;
          if (!f0) {
            id0 = int(packed & 0xffffu);
            copy_panel(2 * pair, id0);
          }
          if (!f1) {
            id1 = int(packed >> 16);
            copy_panel(2 * pair + 1, id1);
          }
        }
      } else {
        id0 = b < si.vis_blocks ? b : -1;
        id1 = b + 1 < si.vis_blocks ? b + 1 : -1;
      }
      ids_s[2 * pair] = id0;
      ids_s[2 * pair + 1] = id1;
      if (!si.sparse) {
        copy_panel(2 * pair, id0);
        copy_panel(2 * pair + 1, id1);
      }
    } else if (lane == 1 && si.sparse) {
      kv_l2_warm(a, cta, pwarp,
                 prod.policy); // dense rows copy immediately: no wait to warm behind
    }
  }
  // Each producer arrives barrier 3 only after its own ID stores and panel-copy issues.  The
  // matching 384-thread consumer sync therefore already waits for all 128 producers and orders
  // ids_s; a separate 128-thread producer rendezvous here would duplicate the handoff.
  asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kBlock)
               : "memory"); // hand ids to consumers (they bar.sync 3)
  prod.item += 1;
}

// ---------------------------------------------------------------------------------------------------
// ATTN consumer side.
// ---------------------------------------------------------------------------------------------------
// Softmax and normalization steps for one head of this slice (the slice = this CTA's 8 slots x 16
// keys):
//   m_s = RN(c * max_k S_k)            (FP32; -inf when the slice has no live key)
//   p_k = 2^(RN(c * S_k) - m_s)        (the reference's `S * c - m` two-rounding form; exp2f within
//   the 2^x budget) l_s = sum_k p_k                     (FP32 sum of the UNROUNDED p_k, any
//   association) P8_k = E4M3(p_k)                    (NO rebias: p_k <= 2^-10 flushes to 0 while
//   still counted in l_s;
//                                        2^-10 < p_k < 2^-6 is E4M3-subnormal with step 2^-9)
//   dead keys (masked slots) contribute nothing; a slice is live iff l_s >= 0.5 (l_s is exactly 0
//   for a dead slice).
// Publishes (lse_s = m_s + log2 l_s, l_s) to arena kAttnStats (dead: (-inf, 0)) and inv_l =
// RN(1/l_s) (dead: 0) to the smem stats slot of this head: the twelve-warp PV epilogue forms out_s
// = B(O_s * inv_l) (RN reciprocal x RN product, inside the x/y accuracy budget; a dead
// slice's output is exactly 0).
__device__ __forceinline__ void softmax_prod_head(const float *score, uint32_t p8_s, float *gstat,
                                                  float *stat_s, const bool (&sv)[4], int h,
                                                  int lane, float c) {
  float s[4];
  float m = -INFINITY;
  const float *score_quad = score + uint32_t(lane) * kAScoreKeyStride + 4 * h;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s[i] = sv[i] ? score_quad[i] : -INFINITY;
    m = fmaxf(m, s[i]);
  }
  m = warp_max(m);
  const float mc = __fmul_rn(m, c); // m_s = RN(c * max S); -inf for a dead slice
  float l = 0.f;
  float p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = 0.f;
    if (s[i] != -INFINITY)
      p[i] = a4_exp2(__fsub_rn(__fmul_rn(s[i], c), mc));
    l += p[i];
  }
  // Each lane of cvt.e4m3x2 has the original independent RN/saturate boundary.
  // Pair real probabilities instead of converting a redundant zero companion.
  const uint32_t bytes = e4m3x2_from_f32(p[0], p[1]) | (e4m3x2_from_f32(p[2], p[3]) << 16);
  l = warp_sum(l);
  const uint32_t pdst =
      p8_s + uint32_t(h & 7) * kAP8PairStride + uint32_t(lane) * 8u + uint32_t(h >> 3) * 4u;
  sts_u32(pdst, bytes);
  if (lane == 0) {
    const bool live = l >= 0.5f;
    const float lse = live ? __fadd_rn(mc, log2f(l)) : -INFINITY; // lse_s in the log2 domain
    *reinterpret_cast<float2 *>(gstat + 2 * h) = make_float2(lse, l);
    stat_s[h] = live ? __frcp_rn(l) : 0.f;
  }
}

// Production H=9 ranks have one more real softmax head than consumer warps. Producer warp 0
// (global warp 8) computes head 8 in the paired P8 image. Barrier 10 contains exactly the
// 256 consumers plus these 32 producer threads and publishes score -> helper.  The later
// full-CTA barrier 12 publishes every consumer/producer P8/stat store to twelve-warp PV.
__device__ __forceinline__ void produce_softmax_head8(const MegaArgs &a, uint8_t *smem,
                                                      uint8_t *arena, int cta, const int32_t *ids_s,
                                                      int lane) {
  const SplitInfo si = split_info(a, cta);
  if (si.split * kBlocksPerSplit >= si.vis_blocks)
    return;
  const float *score = reinterpret_cast<const float *>(smem + kAScoreOff);
  const uint32_t p8_s = smem_u32(smem + kAP8Off);
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  float *gstat = reinterpret_cast<float *>(arena + arena::kAttnStats) +
                 (size_t(si.tok) * kSplits + si.split) * 16 * 2;
  const int qpos = past_of(a) + si.tok;
  const float c =
      __fmul_rn(a.softmax_scale,
                1.4426950408889634f); // softmax: c = RN(sm_scale * log2 e) = kAttnLog2ScaleBits
  // Producer barrier 3 is arrive-only: warp 0 may leave it before warps 1..3 have
  // published their ID pairs. Barrier 10 acquires the consumers, which already waited
  // for all 128 barrier-3 arrivals, so only read/hoist validity after this handoff.
  named_sync(10, 9 * 32);
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = ids_s[slot & 7];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_head(score, p8_s, gstat, stat_s, sv, 8, lane, c);
}

// Production PV repartition: all twelve warps own sixteen consecutive V
// dimensions (two n8 tiles) instead of eight consumer warps owning twenty-four
// (three n8 tiles).  The 96 qmma instructions and each output's four-K-step
// accumulation order are unchanged; an even tile pair needs one ldmatrix.
// Epilogue: out_s[h][d] = B(O_s[h][d] * inv_l[h]) with the per-head inv_l =
// RN(1/l_s) (0 for a dead slice -> out_s = 0) published by the softmax warps through smem
// kAStatsOff; two adjacent dims form one bf16x2 store into the BF16 [16 heads][192] slice image at
// arena kAttnPart.
__device__ __forceinline__ void pv12_compute_store(int H, uint32_t kv_s, uint32_t p8_s,
                                                   const float *stat_s, uint16_t *gpart,
                                                   int global_warp, int lane) {
  float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int g8 = lane >> 2, tig = lane & 3;
    const uint32_t pp = p8_s + uint32_t(g8) * kAP8PairStride + uint32_t(ks * 32 + tig * 4) * 2u;
    const uint2 plo = lds_64(pp);
    const uint2 phi = lds_64(pp + 32u);
    const uint4 af = make_uint4(plo.x, plo.y, phi.x, phi.y);
    const uint32_t vrow =
        kv_s + uint32_t(lane & 7) * kKvPanelStride + uint32_t(4 * ks + (lane >> 3)) * kD + kR;
    const uint32_t panel = vrow + uint32_t(global_warp * 2) * 8u;
    const uint4 b = ldsm_32x16_trans_b8(panel);
    qmma(o[0], af, b.x, b.z);
    qmma(o[1], af, b.y, b.w);
  }
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  const float inv_lo = stat_s[g8],
              inv_hi = stat_s[g8 + 8]; // rows >= H are never stored (value unused)
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int d = global_warp * 16 + nt * 8 + t2;
    if (g8 < H)
      *reinterpret_cast<uint32_t *>(gpart + g8 * 192 + d) =
          pack_bf16x2(__fmul_rn(o[nt][0], inv_lo), __fmul_rn(o[nt][1], inv_lo));
    if (g8 + 8 < H)
      *reinterpret_cast<uint32_t *>(gpart + (g8 + 8) * 192 + d) =
          pack_bf16x2(__fmul_rn(o[nt][2], inv_hi), __fmul_rn(o[nt][3], inv_hi));
  }
}

// Producer warps join production PV after their real KV-panel TMA work.  Their
// own full-mbarrier completion wait supplies the required async->generic proxy
// edge before LDS.  Barrier 12 publishes the completed P8 image to all twelve
// warps; barrier 13 retires every KV read and gpart store before consumers
// release the ring slot and publish kCntSplit.
__device__ __forceinline__ void produce_pv12(const MegaArgs &a, Producer &prod, uint8_t *smem,
                                             uint8_t *arena, int cta, int lane, int pwarp) {
  const SplitInfo si = split_info(a, cta);
  if (si.split * kBlocksPerSplit >= si.vis_blocks)
    return;
  const uint32_t item = prod.item - 1u;
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.full_s + slot * 8u, (item >> 2) & 1u);
  const uint32_t kv_s = prod.ring.ring_s + slot * kRingSlotBytes;
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  const uint32_t p8_s = smem_u32(smem + kAP8Off);
  const float *stat_s = reinterpret_cast<const float *>(smem + kAStatsOff);
  uint16_t *gpart = reinterpret_cast<uint16_t *>(arena + arena::kAttnPart) +
                    (size_t(si.tok) * kSplits + si.split) * 16 * 192;
  pv12_compute_store(a.heads, kv_s, p8_s, stat_s, gpart, kConsumerWarps + pwarp, lane);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
}

__device__ __forceinline__ void op_attn(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                        uint8_t *arena, uint32_t epoch, int cta, int tid, int lane,
                                        int warp, const int32_t *ids_s) {
  const int H = a.heads;
  const SplitInfo si = split_info(a, cta);
  float *score = reinterpret_cast<float *>(smem + kAScoreOff);
  uint8_t *p8 = smem + kAP8Off;
  float *stat_s =
      reinterpret_cast<float *>(smem + kAStatsOff); // per-head inv_l for the PV epilogue
  // BF16 [16 heads][192] normalized slice output and (lse, l) statistics of this (tok, split)
  uint16_t *gpart = reinterpret_cast<uint16_t *>(arena + arena::kAttnPart) +
                    (size_t(si.tok) * kSplits + si.split) * 16 * 192;
  float *gstat = reinterpret_cast<float *>(arena + arena::kAttnStats) +
                 (size_t(si.tok) * kSplits + si.split) * 16 * 2;
  const uint32_t q8_s = smem_u32(smem + kAQ8Off);
  const uint32_t p8_s = smem_u32(p8);

  // qk_ready from the producer (barrier 4: 128 producer arrivals + 256 consumer sync). Q8 fragments
  // of this token (arena, written by QKFIN; qk_ready was acquired by the producer, which ordered
  // its bar 4 arrival after the acquire fence -> the consumers inherit visibility through the
  // barrier) are staged while the producer still waits for rank 0's TopK ids, taking the 4 KiB load
  // off the post-ids critical path.
  asm volatile("barrier.cta.sync 4, %0;" ::"n"(kBlock) : "memory");
  if (si.split * kBlocksPerSplit >= si.vis_blocks) {
    // No valid key exists, so the specified slice is exactly (out=0,lse=-inf,l=0).
    // Do not touch the unproduced KV slot; advancing the private cursor keeps
    // [QK][Wo0..2][KV hole][optional Wo3] identical for the later OPROJ reader.
    cons.skip_release();
    for (int i = tid; i < H * (kV / 2); i += kConsumerThreads)
      reinterpret_cast<uint32_t *>(gpart)[i] = 0u;
    if (tid < H)
      reinterpret_cast<float2 *>(gstat)[tid] = make_float2(-INFINITY, 0.f);
    consumer_sync();
    // Retain one arrival for every split, including empty ones. The 16*epoch
    // target remains correct when a state's device-readable past changes.
    Counter::at(arena, kCntSplit + si.tok).arrive(tid, true);
    return;
  }
  if (tid < 256) {
    const uint4 *src = reinterpret_cast<const uint4 *>(arena + arena::kQ8 + size_t(si.tok) * 4096);
    *reinterpret_cast<uint4 *>(smem + kAQ8Off + tid * 16) = src[tid];
  }
  // Barrier 3 already contains all 256 consumers plus 128 producer arrivals. It orders these
  // generic Q8 stores before QK's generic loads as well as handing off ids_s, so a separate
  // consumer-only rendezvous here would duplicate the same immediately-following edge.
  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kBlock) : "memory");

  // ---- QK: S[h][k] = Q8[h] . K[slot k], warp w -> n8 tiles {2w, 2w+1} (slots 16w..16w+15), 8 k32
  // steps ---- Key slot k = block panel (k & 7), row (k >> 3): tile rows n = 0..7 hit 8 different
  // panels (4-bank stagger).
  const uint32_t item0 = cons.item;
  // Production: the eight Q8 A fragments are ordinary shared data published by barrier 3 and are
  // independent of the KV ring item, so their loads issue before the full-mbarrier wait and their
  // shared latency lands inside the TMA completion shadow instead of after the acquire.
  uint4 aq[kD / 32];
#pragma unroll
  for (int g = 0; g < kD / 32; ++g)
    aq[g] = lds_128(q8_s + g * kFragBytes + lane * 16);
  const uint32_t kv_s = cons.acquire(); // single KV item; released after the PV reads
  cons.skip_release();
  const uint32_t krow0 = kv_s + uint32_t(lane >> 2) * kKvPanelStride + uint32_t(2 * warp) * kD +
                         uint32_t(lane & 3) * 4;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int g = 0; g < kD / 32; ++g) {
    uint4 af;
    af = aq[g];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint32_t addr = krow0 + uint32_t(nt) * kD + g * 32;
      const uint32_t b0 = lds_u32(addr), b1 = lds_u32(addr + 16);
      qmma(acc[nt], af, b0, b1);
    }
  }
  // Key-major production image.  For a fixed store instruction the bank is
  //   quad + 4*head + in_quad (mod 32).
  // Across lane = 4*g8+t this becomes 4*g8 + {0,2,1,3}, a full bank
  // permutation; adding one for the adjacent key or 32 for head+8 preserves it.
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int key = warp * 16 + nt * 8 + t2;
    const int quad = key >> 2, in_quad = key & 3;
    float *lo = score + quad * kAScoreKeyStride + 4 * g8 + in_quad;
    lo[0] = acc[nt][0];
    lo[1] = acc[nt][1];
    float *hi = lo + 4 * 8;
    hi[0] = acc[nt][2];
    hi[1] = acc[nt][3];
  }
  if (H == 9)
    named_sync(10, 9 * 32);
  else
    consumer_sync();

  // ---- softmax per head: warp w -> head w (producer warp 8 -> head 8 when H == 9); lane -> slots
  // 4l..4l+3 ---- inactive paired-image halves are don't-care.
  const float c =
      __fmul_rn(a.softmax_scale,
                1.4426950408889634f); // softmax: c = RN(sm_scale * log2 e) = kAttnLog2ScaleBits
  const int qpos = past_of(a) + si.tok;
  // Production: the four per-lane slot-validity predicates depend only on ids_s (stable after
  // barrier 3), the lane and qpos -- never on the head. Hoisting them out of the two-head loop
  // removes the second head's four ids_s shared reloads and clamp recomputation, which the asm
  // memory clobbers on the P8 stores otherwise keep alive. Predicate values are identical.
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = ids_s[slot & 7];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  // Heads 0..7 stay on consumer warps. Producer warp 8 writes head 8 on H=9 ranks.
  softmax_prod_head(score, p8_s, gstat, stat_s, sv, warp, lane, c);
  // Rows H..15 are mathematically inactive: PV's matching high-row results are
  // discarded by the g8+8 < H store predicate, and tensor-core matrix rows are
  // independent.  Leave those private P8 halves don't-care instead of issuing
  // seven/eight full-row zero stores; head 8 itself is published by producer warp 8.
  // Twelve-warp PV's immediately following barrier 12/384 is the publication
  // edge for both H=8 and H=9.  A terminal 256/288-thread softmax rendezvous
  // here would duplicate that same store -> PV-load ordering edge.

  // Producer warps arrive here through produce_pv12.  The full-CTA handoff
  // orders every P8/stat store before all twelve PV readers.
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  pv12_compute_store(H, kv_s, p8_s, stat_s, gpart, warp, lane);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
  // All twelve warps have retired their KV LDS before the original eight
  // consumer warps contribute the unchanged 256 empty-barrier arrivals.
  const uint32_t slot0 = item0 & (kRingSlots - 1);
  __syncwarp();
  if (lane == 0)
    mbar_arrive_count(cons.ring.empty_s + slot0 * 8, 32);
  // Barrier 13 replaces the production consumer-only publication barrier:
  // it orders every producer/consumer gpart store before the release RED.
  Counter::at(arena, kCntSplit + si.tok).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// Merge + COMBINE: (t, h) = (cta / H, cta % H). Merge of the 16 slices:
//   M = max_s lse_s, w_s = 2^(lse_s - M) (0 for a dead slice), W = sum_s w_s (FP32),
//   acc[d] = sum_s FP32(out_s[d]) * (w_s / W) (FP32 fma chain in slice order), attention = B(acc);
// then Oq = Qmx(B(attention)) (six group-32 MXFP8 groups per head). No l_s, no 1/256 rebias
// factor, no k_scale.
// ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ void op_combine(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                           uint32_t epoch, int cta, int tid, int lane, int warp) {
  const int H = a.heads;
  const int t = cta / H, h = cta - t * H;
  // Warps 6 and 7 consume neither split partials nor statistics once every output warp
  // derives the LSE weights itself below; both enter the immutable-Wo OPROJ snapshot.
  // tid 0 remains a participant and propagates the split acquire to all output warps.
  if (warp >= 6)
    return;
  if (tid == 0)
    Counter::at(arena, kCntSplit + t).spin(16u * epoch);
  named_sync(7, 6 * 32);
  // (lse_s, l_s) of the 16 slices of this (t, h): kAttnStats f32 [t][s][16 heads][2]; only lse_s
  // enters the merge.
  const float *gstat =
      reinterpret_cast<const float *>(arena + arena::kAttnStats) + size_t(t) * kSplits * 32 + 2 * h;
  // The 16 current-invocation BF16 slice outputs of this (t,h,d) are independent of the LSE
  // weight calculation after the kCntSplit acquire.
  float part[kSplits];
  if (warp < 6) {
    const int d = warp * 32 + lane;
    const uint16_t *gpart = reinterpret_cast<const uint16_t *>(arena + arena::kAttnPart) +
                            (size_t(t) * kSplits) * 16 * 192 + h * 192 + d;
#pragma unroll
    for (int s = 0; s < kSplits; ++s)
      part[s] = bf16_bits_to_f32(gpart[size_t(s) * 16 * 192]); // FP32(out_s[d])
  }
  float wl = 0.f; // production: this warp's own register copy of weight w_s[lane] = w_s / W
  // Per-warp register LSE merge: every output warp executes the same sequence on the same
  // statistic bytes. The weight chain follows sixteen independent slice loads and can retire
  // under their memory latency.
  float lse = -INFINITY;
  if (lane < kSplits)
    lse = gstat[lane * 32]; // lse_s (log2 domain), -inf for a dead slice
  const float M = warp_max(lse);
  float w = 0.f;
  if (lane < kSplits && lse != -INFINITY)
    w = a4_exp2(__fsub_rn(lse, M));
  const float W = warp_sum(w);
  // W > 0 for every valid query (at least one live slice, valid domain); the guard only keeps
  // an out-of-domain all-dead query from writing NaN.
  wl = (lane < kSplits && W > 0.f) ? __fdiv_rn(w, W) : 0.f;
  // The six producing warps retain their own BF16-rounded value through MXFP8 quantization.
  if (warp < 6) {
    const int d = warp * 32 + lane;
    float acc = 0.f; // acc[d] = sum_s FP32(out_s[d]) * (w_s / W): FP32 fma chain in slice order
                     // (one rounding per term)
    // Broadcast lane s's register weight; the s=0..15 FP32 fmaf order is unchanged.
#pragma unroll
    for (int s = 0; s < kSplits; ++s)
      acc = fmaf(__shfl_sync(0xffffffffu, wl, s), part[s], acc);
    const float v = round_bf16(acc); // attention output = B(acc) (Merge), then Qmx
    const float amax = warp_max(fabsf(v));
    int e;
    e = mx_exponent_bf16_value(amax);
    const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) &
                        qmx_payload_mask(e); // Qmx rule, zero-group flush
    // Group-major private storage keeps this warp's 32-byte store coalesced while placing
    // all eight token fragments and scale bytes contiguously for every OProj consumer.
    // Within each 32-byte token fragment, pair the two 4-byte MMA B registers needed by
    // one lane: [d0..3,d16..19], [d4..7,d20..23], ... .  The lane permutation still
    // covers exactly one contiguous 32-byte segment, but OProj can fetch b0/b1 together.
    const int g = h * 6 + warp;
    const int pd = ((lane & 15) >> 2) * 8 + (lane >> 4) * 4 + (lane & 3);
    arena[arena::kOPayload + (size_t(g) * kQ + t) * 32 + pd] = uint8_t(pb);
    if (lane == 0) {
      const uint32_t se = uint32_t(mx_scale_byte(e));
      reinterpret_cast<uint16_t *>(arena + arena::kOScales)[size_t(g) * kQ + t] =
          uint16_t(se ? se << 7 : 0x0040u);
    }
  }
  if (warp < 6) {
    // Only warps 0..5 produce current-invocation payload/scales. Their barrier orders those
    // stores before lane 0's release counter while warp 6 begins its immutable-Wo snapshot.
    named_sync(6, 6 * 32);
  }
  Counter::at(arena, kCntOReady).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// OPROJ: consumer CTAs 0..147 stream the 448 independent 16-row Wo
// tiles. Every main keeps three consumer tiles. Helpers 112..143 retain chunks 0..95; helpers
// 144..147 retain the first three chunks of their original four-chunk groups (96..98, 100..102,
// 104..106, 108..110). Dedicated producer-only CTAs 148..151 compute the unchanged fourth chunks
// 99, 103, 107 and 111. The split is at row 48: records 0..7 belong to mains and 8..10 to
// helpers/tail CTAs.
// ---------------------------------------------------------------------------------------------------
constexpr int kOprojHelperCtas = 36;               // consumer helpers 112..147, three pages each
constexpr int kOprojEnd = kOprojCtas + kOprojHelperCtas; // 148: consumers stop here
constexpr int kOprojProdTailBase = kOprojEnd; // 148: producer-only one-page CTAs 148..151
constexpr int kOprojProdEnd = kGrid;          // 152: every physical CTA has a production OPROJ role
constexpr int kOprojProdRegularHelpers =
    kOprojHelperCtas - 4; // 32: original contiguous three-page helpers
constexpr int kOprojProdStridedHelpers = kOprojHelperCtas - kOprojProdRegularHelpers; // 4
static_assert(3 * kOprojProdRegularHelpers + 4 * kOprojProdStridedHelpers == kOprojCtas &&
                  kOprojProdEnd - kOprojProdTailBase == kOprojProdStridedHelpers,
              "tile-3 chunks 0..111 covered exactly once");
static_assert(kOprojEnd <= kOprojProdEnd && kOprojProdEnd == kGrid, "OPROJ CTAs exist");

__device__ __forceinline__ int oproj_items(int cta) { return cta < kOprojProdTailBase ? 3 : 1; }
__device__ __forceinline__ int oproj_chunk(int cta, int item) {
  if (cta < kOprojCtas)
    return cta;
  const int helper = cta - kOprojCtas;
  if (cta < kOprojProdTailBase) {
    if (helper < kOprojProdRegularHelpers)
      return 3 * helper + item;
    return 3 * kOprojProdRegularHelpers + 4 * (helper - kOprojProdRegularHelpers) + item;
  }
  return 3 * kOprojProdRegularHelpers + 4 * (cta - kOprojProdTailBase) + 3;
}
__device__ __forceinline__ int oproj_tile(int cta, int item) { return cta < kOprojCtas ? item : 3; }

__device__ __forceinline__ void produce_oproj_pages(const MegaArgs &a, Producer &prod, int cta) {
  const uint32_t pb = oproj_page_bytes(a.heads);
#pragma unroll 1
  for (int item = 0; item < oproj_items(cta); ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}

// Production CTAs 148..151 each own one tile-3 page. Their four producer warps have no ATTN, owner,
// gather, or consumer OProj tail, so use them for that tile instead of leaving helpers 144..147
// with a four-page tail. Each producer warp owns two original split-K planes, accumulates both FP32
// shares, and stores them into the otherwise unused row-48..63 portion of the eight fold slabs.
// Warp 0 folds planes 0..7 in FP32 and performs the single prescribed BF16 RN-even wire conversion.
// Pages 0..2 remain on the consumers unchanged.
__device__ __forceinline__ void producer_oproj_step(uint32_t page_s, uint32_t scale_off,
                                                    const uint8_t *act, const uint16_t *asc, int g,
                                                    int lane, float (&run)[4]) {
  const int btok = lane >> 2, stok = (lane & 3) * 2;
  const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
  const uint2 bv =
      *reinterpret_cast<const uint2 *>(act + (size_t(g) * kQ + btok) * 32 + (lane & 3) * 8);
  const uint32_t sw = lds_u32(page_s + scale_off + uint32_t(g) * 32u + uint32_t(lane >> 2) * 4u);
  const uint32_t sv = *reinterpret_cast<const uint32_t *>(asc + size_t(g) * kQ + stok);
  const float sa_lo = __uint_as_float(sw << 16), sa_hi = __uint_as_float(sw & 0xffff0000u);
  const float sb_lo = __uint_as_float(sv << 16), sb_hi = __uint_as_float(sv & 0xffff0000u);
  float d[4];
  qmma_zero(d, aw, bv.x, bv.y);
  ia_scaled_accumulate_pair(run[0], run[2], d[0], d[2], sa_lo, sa_hi, sb_lo);
  ia_scaled_accumulate_pair(run[1], run[3], d[1], d[3], sa_lo, sa_hi, sb_hi);
}

__device__ __forceinline__ void produce_oproj_tail4(const MegaArgs &a, Producer &prod,
                                                    uint8_t *smem, uint8_t *arena, uint32_t epoch,
                                                    int cta, int ptid) {
  const int lane = ptid & 31, pwarp = ptid >> 5;
  const int H = a.heads, G = oproj_groups(H);
  const uint32_t item = prod.item - 1u; // the dedicated tail page is this CTA's final item
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.full_s + slot * 8u, (item >> 2) & 1u);
  const uint32_t page_s = prod.ring.ring_s + slot * kRingSlotBytes;

  if (ptid == 0)
    Counter::at(arena, kCntOReady).spin(uint32_t(kQ * H) * epoch);
  producer_sync(); // propagate OReady acquire to all four warps

  const uint8_t *act = arena + arena::kOPayload; // production [group][token][32]
  const uint16_t *asc =
      reinterpret_cast<const uint16_t *>(arena + arena::kOScales); // exact BF16 bits [group][token]
  const uint32_t scale_off = page_scale_off(1, G);
  // Preserve the consumer form's eight logical split-K planes and each plane's exact K-group order:
  // producer warp p computes the planes of consumer warps p and p+4 as two independent chains.
  const int w0 = pwarp, w1 = pwarp + kProducerWarps;
  const int g0 = H == 9 ? (w0 < 6 ? w0 * 7 : 42 + (w0 - 6) * 6) : w0 * 6;
  const int g1 = H == 9 ? (w1 < 6 ? w1 * 7 : 42 + (w1 - 6) * 6) : w1 * 6;
  const int n0 = H == 9 && w0 < 6 ? 7 : 6;
  const int n1 = H == 9 && w1 < 6 ? 7 : 6;
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    if (i < n0)
      producer_oproj_step(page_s, scale_off, act, asc, g0 + i, lane, run0);
    if (i < n1)
      producer_oproj_step(page_s, scale_off, act, asc, g1 + i, lane, run1);
  }

  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);
  store_partial(fold, kOprojFoldPitch, w0, 3, lane, run0);
  store_partial(fold, kOprojFoldPitch, w1, 3, lane, run1);
  producer_sync(); // publish all eight logical fold planes to warp 0

  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  if (ptid < kQ * kHelperRecords) {
    const int t = ptid / kHelperRecords;
    const int rec_local = ptid - t * kHelperRecords;
    const int rec = kMainRecords + rec_local;
    const int r = 48 + kAttnRsRecElems * rec_local;
    float sum[kAttnRsRecElems] = {};
    uint32_t fw_s = smem_u32(fold + size_t(t) * kOprojFoldPitch + r);
    constexpr uint32_t kFoldWarpStride = kQ * kOprojFoldPitch * sizeof(float);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      uint2 v = lds_64(fw_s);
      ia_add_pair(sum[0], sum[1], __uint_as_float(v.x), __uint_as_float(v.y));
      v = lds_64(fw_s + 8u);
      ia_add_pair(sum[2], sum[3], __uint_as_float(v.x), __uint_as_float(v.y));
      if (r + 4 < 64) {
        v = lds_64(fw_s + 16u);
        ia_add_pair(sum[4], sum[5], __uint_as_float(v.x), __uint_as_float(v.y));
      }
      fw_s += kFoldWarpStride;
    }
    const int chunk = oproj_chunk(cta, 0);
    const int owner = chunk / 7, cprime = chunk - owner * 7;
    st_rec(a.peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, t, rec),
           pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]), pack_bf16x2(sum[4], sum[5]),
           epoch);
  }
}
// ATTN CTAs interleave the ring as [qk pages][3 Wo pages][KV item][optional 4th Wo page]:
// production moves the four suffix pages to helper CTAs.
constexpr int kOprojPrefixItems = 3;
__device__ __forceinline__ void produce_oproj_prefix(const MegaArgs &a, Producer &prod, int cta) {
  const uint32_t pb = oproj_page_bytes(a.heads);
#pragma unroll 1
  for (int item = 0; item < kOprojPrefixItems; ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}

__device__ __forceinline__ void op_oproj(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                         uint8_t *arena, uint32_t epoch, int cta, int tid, int lane,
                                         int warp) {
  const int H = a.heads;
  const int G = oproj_groups(H);
  // Six static groups per warp, plus one for warps 0..5 at H=9: balanced 7/7/7/7/7/7/6/6
  // instead of 7/7/7/7/7/7/7/5.  H=8 uses exactly six groups on every warp.
  const int g0 = H == 9 ? (warp < 6 ? warp * 7 : 42 + (warp - 6) * 6) : warp * 6;
  const bool has_seventh = H == 9 && warp < 6;
  const uint32_t scale_off = page_scale_off(1, G);
  int nitems = oproj_items(cta);
  // ATTN CTAs: the ring ran [qk][Wo 0..2][KV].
  const bool split = cta < kAttnCtas;
  Consumer wo{cons.ring, split ? cons.item - uint32_t(kOprojPrefixItems + 1) : cons.item};

  // Production-only downstream prologue: Wo0/Wo1/Wo2 are immutable and already full-published
  // independently of COMBINE. Snapshot this warp's complete A fragments and packed scale words
  // before waiting for the dynamic O activation.
  constexpr int kSnapshotItems = 3;
  uint4 wo_pre_a[kSnapshotItems][7];
  uint32_t wo_pre_scale[kSnapshotItems][7];
#pragma unroll
  for (int item = 0; item < kSnapshotItems; ++item) {
    const uint32_t page_s = wo.acquire();
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int g = g0 + i;
      wo_pre_a[item][i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      wo_pre_scale[item][i] =
          lds_u32(page_s + scale_off + uint32_t(g) * 32u + uint32_t(lane >> 2) * 4u);
    }
    if (has_seventh) {
      const int g = g0 + 6;
      wo_pre_a[item][6] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      wo_pre_scale[item][6] =
          lds_u32(page_s + scale_off + uint32_t(g) * 32u + uint32_t(lane >> 2) * 4u);
    }
    if (item == 0 && split && nitems > kOprojPrefixItems)
      wo.release(lane); // Wo3 may reuse Wo0's slot
    else
      wo.skip_release(); // terminal page: advance private view
  }

  Counter::at(arena, kCntOReady).wait(tid, uint32_t(8 * H) * epoch);
  const uint8_t *act = arena + arena::kOPayload; // [G][8 tok][32]
  const uint8_t *asc = arena + arena::kOScales;
  const uint16_t *asc_bf =
      reinterpret_cast<const uint16_t *>(arena + arena::kOScales); // production [G][8]
  const int btok = lane >> 2;                                      // b-fragment token of this lane
  const int stok = (lane & 3) * 2;                                 // scale-pair tokens stok, stok+1
  uint32_t b0[7], b1[7];
  float sb_lo[7], sb_hi[7];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int g = g0 + i;
    const uint8_t *p = act + (size_t(g) * kQ + btok) * 32 + (lane & 3) * 8;
    const uint2 bv = *reinterpret_cast<const uint2 *>(p);
    b0[i] = bv.x;
    b1[i] = bv.y;
    const uint32_t sv = *reinterpret_cast<const uint32_t *>(asc_bf + size_t(g) * kQ + stok);
    sb_lo[i] = __uint_as_float(sv << 16);
    sb_hi[i] = __uint_as_float(sv & 0xffff0000u);
  }
  if (has_seventh) {
    const int g = g0 + 6;
    const uint8_t *p = act + (size_t(g) * kQ + btok) * 32 + (lane & 3) * 8;
    const uint2 bv = *reinterpret_cast<const uint2 *>(p);
    b0[6] = bv.x;
    b1[6] = bv.y;
    const uint32_t sv = *reinterpret_cast<const uint32_t *>(asc_bf + size_t(g) * kQ + stok);
    sb_lo[6] = __uint_as_float(sv << 16);
    sb_hi[6] = __uint_as_float(sv & 0xffff0000u);
  }
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);
  // A 64-float token pitch aliases all four token subgroups onto the same eight banks in each qmma
  // result store. Production pads to 68 so the four subgroup bases advance by eight banks.
  constexpr int kFoldPitch = kOprojFoldPitch;

  // Pages 0..2 use the exact bytes snapshotted above. Interleave their independent
  // K-group work so three qmma instructions can be in flight before any result is
  // consumed; each page's FP32 FMA chain still visits groups 0..5[/6] identically.
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
  float run2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint32_t sw0 = wo_pre_scale[0][i], sw1 = wo_pre_scale[1][i], sw2 = wo_pre_scale[2][i];
    const float sa0_lo = __uint_as_float(sw0 << 16), sa0_hi = __uint_as_float(sw0 & 0xffff0000u);
    const float sa1_lo = __uint_as_float(sw1 << 16), sa1_hi = __uint_as_float(sw1 & 0xffff0000u);
    const float sa2_lo = __uint_as_float(sw2 << 16), sa2_hi = __uint_as_float(sw2 & 0xffff0000u);
    float d0[4], d1[4], d2[4];
    qmma_zero(d0, wo_pre_a[0][i], b0[i], b1[i]);
    qmma_zero(d1, wo_pre_a[1][i], b0[i], b1[i]);
    qmma_zero(d2, wo_pre_a[2][i], b0[i], b1[i]);
    ia_scaled_accumulate_pair(run0[0], run0[2], d0[0], d0[2], sa0_lo, sa0_hi, sb_lo[i]);
    ia_scaled_accumulate_pair(run0[1], run0[3], d0[1], d0[3], sa0_lo, sa0_hi, sb_hi[i]);
    ia_scaled_accumulate_pair(run1[0], run1[2], d1[0], d1[2], sa1_lo, sa1_hi, sb_lo[i]);
    ia_scaled_accumulate_pair(run1[1], run1[3], d1[1], d1[3], sa1_lo, sa1_hi, sb_hi[i]);
    ia_scaled_accumulate_pair(run2[0], run2[2], d2[0], d2[2], sa2_lo, sa2_hi, sb_lo[i]);
    ia_scaled_accumulate_pair(run2[1], run2[3], d2[1], d2[3], sa2_lo, sa2_hi, sb_hi[i]);
  }
  if (has_seventh) {
    const uint32_t sw0 = wo_pre_scale[0][6], sw1 = wo_pre_scale[1][6], sw2 = wo_pre_scale[2][6];
    const float sa0_lo = __uint_as_float(sw0 << 16), sa0_hi = __uint_as_float(sw0 & 0xffff0000u);
    const float sa1_lo = __uint_as_float(sw1 << 16), sa1_hi = __uint_as_float(sw1 & 0xffff0000u);
    const float sa2_lo = __uint_as_float(sw2 << 16), sa2_hi = __uint_as_float(sw2 & 0xffff0000u);
    float d0[4], d1[4], d2[4];
    qmma_zero(d0, wo_pre_a[0][6], b0[6], b1[6]);
    qmma_zero(d1, wo_pre_a[1][6], b0[6], b1[6]);
    qmma_zero(d2, wo_pre_a[2][6], b0[6], b1[6]);
    ia_scaled_accumulate_pair(run0[0], run0[2], d0[0], d0[2], sa0_lo, sa0_hi, sb_lo[6]);
    ia_scaled_accumulate_pair(run0[1], run0[3], d0[1], d0[3], sa0_lo, sa0_hi, sb_hi[6]);
    ia_scaled_accumulate_pair(run1[0], run1[2], d1[0], d1[2], sa1_lo, sa1_hi, sb_lo[6]);
    ia_scaled_accumulate_pair(run1[1], run1[3], d1[1], d1[3], sa1_lo, sa1_hi, sb_hi[6]);
    ia_scaled_accumulate_pair(run2[0], run2[2], d2[0], d2[2], sa2_lo, sa2_hi, sb_lo[6]);
    ia_scaled_accumulate_pair(run2[1], run2[3], d2[1], d2[3], sa2_lo, sa2_hi, sb_hi[6]);
  }
  store_partial(fold, kFoldPitch, warp, 0, lane, run0);
  store_partial(fold, kFoldPitch, warp, 1, lane, run1);
  store_partial(fold, kFoldPitch, warp, 2, lane, run2);

#pragma unroll 1
  for (int item = kSnapshotItems; item < nitems; ++item) {
    if (split && item == kOprojPrefixItems)
      wo.skip_release(); // hop over the KV item's ring index
    const uint32_t page_s = wo.acquire();
    float next[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int g = g0 + i;
      const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi;
      wt_scale_pair_bf(page_s, scale_off, g, lane, sa_lo, sa_hi);
      float d[4];
      qmma_zero(d, aw, b0[i], b1[i]);
      ia_scaled_accumulate_pair(next[0], next[2], d[0], d[2], sa_lo, sa_hi, sb_lo[i]);
      ia_scaled_accumulate_pair(next[1], next[3], d[1], d[3], sa_lo, sa_hi, sb_hi[i]);
    }
    if (has_seventh) {
      const int g = g0 + 6;
      const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi;
      wt_scale_pair_bf(page_s, scale_off, g, lane, sa_lo, sa_hi);
      float d[4];
      qmma_zero(d, aw, b0[6], b1[6]);
      ia_scaled_accumulate_pair(next[0], next[2], d[0], d[2], sa_lo, sa_hi, sb_lo[6]);
      ia_scaled_accumulate_pair(next[1], next[3], d[1], d[3], sa_lo, sa_hi, sb_hi[6]);
    }
    wo.skip_release(); // pages 1.. are terminal after the early Wo0 retirement
    store_partial(fold, kFoldPitch, warp, item, lane, next);
  }
  consumer_sync();
  // Fused FP32 fold + BF16 wire publication. Production mains own rows 0..47 (records 0..7) and
  // helpers own rows 48..63 (records 8..10). BF16 rounding occurs only after the complete local
  // FP32 warp fold: Tb_r = B(T_r), the o_proj reference floor (one BF16 rounding per complete
  // rank-local o_proj partial; an FP32 wire would be tie-or-better).
  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  int chunk = -1, t = 0, rec = 0, r = 0, row_end = 0;
  if (cta < kOprojCtas) {
    int nrec = kMainRecords;
    if (tid < kQ * nrec) {
      t = tid / nrec;
      rec = tid - t * nrec;
      r = kAttnRsRecElems * rec;
      chunk = cta;
      row_end = nitems * 16;
    }
  } else if (tid < nitems * kQ * kHelperRecords) {
    const int item = tid / (kQ * kHelperRecords);
    const int rem = tid - item * (kQ * kHelperRecords);
    t = rem / kHelperRecords;
    const int rec_local = rem - t * kHelperRecords;
    rec = kMainRecords + rec_local;
    r = item * 16 + kAttnRsRecElems * rec_local;
    chunk = oproj_chunk(cta, item);
    row_end = item * 16 + 16;
  }
  if (chunk >= 0) {
    float sum[kAttnRsRecElems] = {};
    uint32_t fw_s = smem_u32(fold + size_t(t) * kFoldPitch + r);
    constexpr uint32_t kFoldWarpStride = kQ * kFoldPitch * sizeof(float);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      // The six-float record begins on an 8-byte boundary. Three vector loads
      // replace six scalar shared loads without changing the warp-0..7 RN-add order.
      uint2 v = lds_64(fw_s);
      ia_add_pair(sum[0], sum[1], __uint_as_float(v.x), __uint_as_float(v.y));
      v = lds_64(fw_s + 8u);
      ia_add_pair(sum[2], sum[3], __uint_as_float(v.x), __uint_as_float(v.y));
      if (r + 4 < row_end) {
        v = lds_64(fw_s + 16u);
        ia_add_pair(sum[4], sum[5], __uint_as_float(v.x), __uint_as_float(v.y));
      }
      fw_s += kFoldWarpStride;
    }
    const int owner = chunk / 7, cprime = chunk - owner * 7;
    st_rec(a.peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, t, rec),
           pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]), pack_bf16x2(sum[4], sum[5]),
           epoch);
  }
}

} // namespace attn
} // namespace m3
