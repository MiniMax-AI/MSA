#pragma once
#include "ia_m3_collective.cuh"
#include "ia_m3_mma.cuh"
#include "ia_m3_proj.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace attn {

__device__ __forceinline__ int proj_ctas(int H) { return 64 + 14 * (H - 3); }
__device__ __forceinline__ int resid_base(int H) { return 8 * H + 8; }
constexpr int kAttnCtas = 128;
constexpr int kSplits = 16;
constexpr int kKeysPerSplit = 128;
constexpr int kBlocksPerSplit = 8;
static_assert(kSplits * kBlocksPerSplit == kTopK,
              "the 16 splits of 8 blocks cover the top-k window");
// Active splits of the query at history position qpos: split s is active iff s * kBlocksPerSplit <
// vis_blocks. The one definition shared by the attention CTAs (an inactive split publishes nothing)
// and COMBINE (it does not wait for one); vis is clamped at 0 so a negative qpos gives an empty
// mask instead of an undefined shift.
__device__ __forceinline__ uint32_t split_act_mask(int qpos) {
  const int vis = max(qpos / kBlockTokens + 1, 0);
  return (1u << min(kSplits, (vis + kBlocksPerSplit - 1) / kBlocksPerSplit)) - 1u;
}
constexpr int kGatherBase = 120;
constexpr int kGather2Base = 144;
constexpr int kGather3Base = 112;
constexpr int kGather4Base = 136;
static_assert(kGatherBase + kQ <= kGather4Base && kGather4Base + kQ <= kGather2Base &&
                  kGather2Base + kQ <= kGrid && kGather3Base + kQ <= kGatherBase,
              "four disjoint gather cohorts fit the 152-CTA grid");

constexpr uint32_t kAQ8Off = 0;
constexpr uint32_t kAIdsOff = 4096;
constexpr uint32_t kAScoreOff = 4224;
constexpr uint32_t kAScoreStride = 132;

constexpr uint32_t kAScoreKeyStride = 65;
static_assert(32 * kAScoreKeyStride <= 16 * kAScoreStride,
              "key-major score image fits the score region");
constexpr uint32_t kAP8Stride = 144;

constexpr uint32_t kAP8PairStride = 288;
constexpr uint32_t kAP8Off = kAScoreOff + 16 * kAScoreStride * 4;
static_assert(8 * kAP8PairStride <= 16 * kAP8Stride, "P8 pair image fits the P8 region");
constexpr uint32_t kAStatsOff = kAP8Off + 16 * kAP8Stride;

constexpr uint32_t kAVtOff = (kAStatsOff + 128 + 127) & ~127u;
constexpr int kAStatLse = 16; // stat_s[h] = 1 / l, stat_s[kAStatLse + h] = lse (head h < 16)
static_assert(kAStatsOff + 2 * kAStatLse * 4 <= kAVtOff, "split stats: 1 / l and lse per head");
constexpr uint32_t kAVtStride = 144;
constexpr uint32_t kAPartOff = kAVtOff + 192 * kAVtStride;
constexpr uint32_t kAEnd = kAPartOff + 16 * 192 * 4;
static_assert(kAEnd <= kOpScratchBytes, "attention scratch fits");

constexpr uint32_t kKvPanelStride = kBlockTokens * kD + 16;
static_assert(kBlocksPerSplit * kKvPanelStride <= kRingSlotBytes,
              "8 KV block panels fit one ring slot");

constexpr uint32_t kOActOff = 0;
constexpr uint32_t kOScaleOff = 8 * (1728 + 16);
constexpr uint32_t kOFoldOff = (kOScaleOff + 54 * 8 + 127) & ~127u;
constexpr int kOprojFoldPitch = 68;
constexpr uint32_t kORowsOff = kOFoldOff + kConsumerWarps * kQ * kOprojFoldPitch * 4;
static_assert(kORowsOff + kQ * 64 * 4 <= kOpScratchBytes, "oproj scratch fits");


constexpr int kQkGroups = kProjPageK / 32;
__device__ __forceinline__ int qk_head_of_cta(int cta) {
  return cta < 64 ? (cta >> 4) : 4 + (cta - 64) / 14;
}
__device__ __forceinline__ int qk_head_base(int h) { return h < 4 ? 16 * h : 64 + 14 * (h - 4); }
// Two QKFIN CTAs per head h (H + 1 heads incl. K): CTA 128 + h runs tokens 0..3, CTA 128 + (H + 1)
// + h tokens 4..7.
__device__ __forceinline__ int qkfin_cta_head(int cta, int H) {
  return cta >= kAttnCtas && cta < kAttnCtas + 2 * (H + 1) ? (cta - kAttnCtas) % (H + 1) : -1;
}
static_assert(kAttnCtas + 2 * (kMaxHeads + 1) <= kGrid && kAttnCtas >= 8 * kMaxHeads,
              "QKFIN CTAs carry no ATTN / COMBINE role");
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

__device__ __forceinline__ int qk_tile_slots(int t) {
  const int h = t >> 4;
  if (h < 4)
    return 2;
  const int pair = (t & 15) >> 1;
  return (7 * pair + 6) / 4 - (7 * pair) / 4 + 1;
}

// Page 1's bf16 weight-scale block of PROJ item i (at most four items per CTA) in op scratch,
// between the packed xq pages and the PROJ fold: page 0 (fragments + scales) and page 1's fragments
// fill the ring slot exactly.
constexpr uint32_t kQkScaleBytes = kQkPageBytes - kQkFragBytes;
constexpr uint32_t kQkWscOff = 36864;
static_assert(4 * arena::kXqPkPage <= kQkWscOff && proj::kNormStageBytes <= kQkWscOff &&
                  kQkWscOff + 4 * kQkScaleBytes <= proj::kRedOff && kQkScaleBytes == 1024,
              "page-1 scale blocks fit between the xq pages / NORM rows and the PROJ fold");
__device__ __forceinline__ void produce_qk_pages(Producer &prod, const uint8_t *qk_pages, int cta,
                                                 uint32_t wsc_s) {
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

// act_s: packed xq page (kXqPkRow): B words k 4c.., 16 + 4c.. of row lane >> 2 = the 8 bytes at 8c
// of the group.
__device__ __forceinline__ void qk_mx_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off,
                                            uint32_t wsc1_s, int g, uint32_t act_s,
                                            uint32_t act_stride, uint32_t scl_s, int act_group,
                                            int lane, float (&run0)[4], float (&run1)[4]) {
  const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
  const uint4 a0 = lds_128(page0_s + off), a1 = lds_128(page1_s + off);
  const uint2 bw = lds_64(act_s + uint32_t(lane >> 2) * act_stride + uint32_t(act_group) * 32u +
                          uint32_t(lane & 3) * 8u);
  const uint32_t b0 = bw.x, b1 = bw.y;
  float sa0_lo, sa0_hi, sa1_lo, sa1_hi, sb_lo, sb_hi;
  wt_scale_pair_bf(page0_s, scale_off, g, lane, sa0_lo, sa0_hi);
  wt_scale_pair_bf(wsc1_s, 0u, g, lane, sa1_lo, sa1_hi);
  act_scale_pair_bf(scl_s, act_group, lane, sb_lo, sb_hi);
  float d0[4], d1[4];
  qmma_zero(d0, a0, b0, b1);
  qmma_zero(d1, a1, b0, b1);
  ia_scaled_accumulate_quad(run0, d0, sa0_lo, sa0_hi, sb_lo, sb_hi);
  ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo, sb_hi);
}

__device__ __forceinline__ uint64_t *qk_part_base(uint8_t *arena, int h, int slot, int tok) {
  return reinterpret_cast<uint64_t *>(arena + arena::kQkPart) +
         ((size_t(h) * 3 + slot) * kQ + tok) * 256;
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
static_assert(arena::kQkPart + size_t(kMaxHeads + 1) * 3 * kQ * 256 * 8 <= arena::kAttnStats &&
                  arena::kQkPart % 16 == 0,
              "QK partial records (10 heads x 3 slots x 8 tokens x 256 x 8 B) fit the unused "
              "attention partial range");

constexpr int kQkFold2Pitch = 36;
constexpr int kQkFold4Pitch = 68;

__device__ __forceinline__ void qk_flush2(uint8_t *smem, uint8_t *arena, int tile0, int slot0,
                                          int tile1, int slot1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4],
                                          uint32_t epoch) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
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

static_assert(proj::kFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 <= kOpScratchBytes,
              "four-tile projection fold fits op scratch");
__device__ __forceinline__ void qk_flush4(uint8_t *smem, uint8_t *arena, int h, int lc, int pair0,
                                          int pair1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4],
                                          uint32_t epoch) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  store_partial(fold, kQkFold4Pitch, warp, 2, lane, run0);
  store_partial(fold, kQkFold4Pitch, warp, 3, lane, run1);
  consumer_sync();
  {

    const int tok = tid >> 6, row = tid & 63;
    const int pair = row < 32 ? pair0 : pair1;
    const int rel = row & 31;
    const int tile = 16 * h + 2 * pair + (rel >> 4);
    const int slot = qk_pair_slot(h, lc, pair);
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const size_t base = (size_t(w) * kQ + tok) * kQkFold4Pitch + row;
      ia_add_pair(s0, s1, fold[base], fold[base + 4 * kQkFold4Pitch]);
    }
    qk_part_store(qk_part_at(arena, tile, slot, tok, rel & 15), s0, epoch);
    qk_part_store(qk_part_at(arena, tile, slot, tok + 4, rel & 15), s1, epoch);
  }
  consumer_sync();
}

// Packed xq pages of a PROJ CTA (n = 3 or 4 items; page i lands at proj::kActOff + i x kXqPkPage):
// lane 0 of consumer warps 0..3 (w = the warp, w < n) each poll replica (cta + w) & 3 of
// kCntXqReady for target (kQ x kNormSlices x epoch = 64 epoch; every NORM CTA adds 1 to all four
// replicas with relaxed red.add behind one fence.acq_rel.gpu, so any one replica at the target
// witnesses all 64 release fences) while watching the shared flag issued. A poller whose replica
// reaches the target executes fence.acquire.gpu and then atomicExch(issued, 1): the thread that
// flips the flag 0 -> 1 is the one issuer, every other poller returns; a poller that finds the
// flag set inside its loop returns without a fence (the pages reach the consumer threads through
// xq_bar, not through this counter). The issuer executes fence.proxy.async.global (generic-proxy
// stores of the NORM CTAs -> async-proxy bulk reads) and issues every page in order:
// arrive.expect_tx of kXqPkPage bytes on xq_bar[i] (count 1, armed once per launch) and the bulk
// copy of packed page (ks0 + i) mod kProjPages from kXqAttnPk; op_proj waits xq_bar[i] at parity
// 0. The flag is zeroed once by the launch's setup block ahead of its __syncthreads and claimed
// once per launch.
__device__ __forceinline__ void proj_xq_issue_first_ready(uint8_t *smem, uint8_t *arena,
                                                          uint32_t xq_bar, int cta, int w,
                                                          uint32_t target, uint32_t *issued) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  const int n = end - begin;
  if (w >= n)
    return;
  const Counter c = rep_counter(arena, kCntXqReady, cta + w);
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

__device__ __forceinline__ void op_proj(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                        uint8_t *arena, uint32_t xq_bar, uint32_t epoch, int cta,
                                        int tid, int lane, int warp) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  static_assert(kQkGroups == 32 && 4 * arena::kXqPkPage <= proj::kRedOff,
                "packed xq pages of a PROJ CTA (at most four items) fit below the PROJ scratch");
  const uint32_t act_s = smem_u32(smem + proj::kActOff);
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
    mbar_wait(xq_bar + 8u * uint32_t(item - begin), 0);
    const uint32_t slot_s = cons.acquire();
    const uint32_t page_s = act_s + uint32_t(item - begin) * arena::kXqPkPage;
    const uint32_t wsc1_s = smem_u32(smem + kQkWscOff) + uint32_t(item - begin) * kQkScaleBytes;
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const int g = warp * 4 + g4;
      qk_mx_step2(slot_s, slot_s + kQkPageBytes, kScaleOff, wsc1_s, g, page_s, arena::kXqPkRow,
                  page_s + arena::kXqPkScaleOff, g, lane, run0, run1);
    }
    cons.release(lane);
  }
  cp_async_wait_all();
  if (cur_pair != first_pair) {
    qk_flush4(smem, arena, h, lc, first_pair, cur_pair, tid, lane, warp, run0, run1, epoch);
  } else {
    const int tile0 = 16 * h + 2 * cur_pair;
    const int slot = qk_pair_slot(h, lc, cur_pair);
    qk_flush2(smem, arena, tile0, slot, tile0 + 1, slot, tid, lane, warp, run0, run1, epoch);
  }
}

constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kQ * 16 * 4;
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4;
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");

constexpr uint32_t kQfPreRopeOff = 76800;
constexpr uint32_t kQfPreGammaOff = kQfPreRopeOff + kQ * kR * 4;
static_assert(kQfPreRopeOff >= proj::kFoldOff + kConsumerWarps * kQ * kQkFold4Pitch * 4 &&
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

__device__ __forceinline__ void op_qkfin(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                         uint32_t epoch, int cta, int h, int tid, int lane,
                                         int warp, int H) {
  const bool is_k = (h == H);
  const int kpast = is_k ? past_of(a) : 0;

  __nv_bfloat16 *gamma_s = reinterpret_cast<__nv_bfloat16 *>(smem + (kQfPreGammaOff));
  if ((warp >> 2) != (cta - kAttnCtas) / (H + 1))
    return;

  const int tok = warp;
  const int ti = 16 * h + (lane >> 1);
  uint4 raw;
  {
    const uint64_t *part = qk_part_base(arena, h, 0, tok) + 4 * lane;
    const int slots = qk_tile_slots(ti);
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
    for (;;) {
      uint32_t miss = 0u;
#pragma unroll
      for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (((pending >> (4 * s + q)) & 1u) &&
              (uint32_t(lo[s][q] >> 32) != epoch || uint32_t(hi[s][q] >> 32) != epoch))
            miss |= 1u << (4 * s + q);
      if (!miss)
        break;
#pragma unroll
      for (int s = 0; s < 3; ++s)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if ((miss >> (4 * s + q)) & 1u)
            ld_rec_gpu(part + s * (kQ * 256) + (q >> 1) * 128 + (q & 1) * 2, lo[s][q], hi[s][q]);
      pending = miss;
    }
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

  static_assert(torch_reduce_bw(kQ * 8, kD) == 32 && torch_reduce_bw(kQ * 9, kD) == 32 &&
                    torch_reduce_bw(kQ, kD) == 64,
                "qk norm layouts");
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

  const float *rope_s = reinterpret_cast<const float *>(smem + (kQfPreRopeOff)) + tok * kR;
  if (lane < 8) {
    const bool lo = lane < 4;
    const int partner = lo ? lane + 4 : lane - 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const int d = (lo ? lane : lane - 4) * 8 + i;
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

  const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) | (e4m3x2_from_f32(v[2], v[3]) << 16);
  const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) | (e4m3x2_from_f32(v[6], v[7]) << 16);
  if (is_k) {

    uint8_t *row_c = a.cache + (size_t(kpast) + tok) * kD + lane * 8;
    *reinterpret_cast<uint2 *>(row_c) = make_uint2(qlo, qhi);
    st_rec_gpu(arena + arena::k8_rec_off(tok, lane), qlo, qhi, 0u, epoch);
  } else {
    st_rec_gpu(arena + arena::q8_rec_off(tok, h, lane), qlo, qhi, 0u, epoch);
  }
}

struct SplitInfo {
  int tok, split, vis_blocks, qpos;
  bool sparse;
};

__device__ __forceinline__ float a4_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ SplitInfo split_info(const MegaArgs &a, int cta) {
  SplitInfo s;
  s.tok = cta >> 4;
  s.split = cta & 15;
  s.qpos = past_of(a) + s.tok;
  s.vis_blocks = s.qpos / kBlockTokens + 1;
  s.sparse = s.vis_blocks > kTopK;
  return s;
}
__device__ __forceinline__ bool split_active(const SplitInfo &si) {
  return (split_act_mask(si.qpos) >> si.split) & 1u;
}

constexpr uint32_t kKvWarmChunk = 4 * kBlockTokens * kD;
constexpr uint32_t kKvWarmMaxChunks = 16;
constexpr size_t kKvWarmCoverageBytes = size_t(kAttnCtas) * kKvWarmMaxChunks * kKvWarmChunk;
__device__ __forceinline__ bool kv_l2_warm_uses_helpers(const MegaArgs &a) {
  return size_t(past_of(a) + kQ) * kD > kKvWarmCoverageBytes;
}
// Tail warm of the KV cache by the attention producers of an active sparse split (one non-owner
// lane per producer warp, part = the producer warp): chunk g = cta + kAttnCtas x j of kKvWarmChunk
// bytes, counted back from the end of the past + kQ rows (bytes = (past_of(a) + kQ) x kD),
// g below nall = bytes / kKvWarmChunk, j = part, part + 4, .. below min(ceil(nall / kAttnCtas),
// kKvWarmMaxChunks). Value-free L2 prefetch. Without kIdsEarly, a cache beyond kKvWarmCoverageBytes
// is warmed by the helper CTAs (kv_l2_warm_uses_helpers) in place of this tail warm. kIdsEarly (the
// launch selected by a.ids_early != 0): the producers warm the selected blocks in
// kv_prefetch_selected; neither the tail warm nor the helper warm runs.
template <bool kIdsEarly>
__device__ __forceinline__ void kv_l2_warm(const MegaArgs &a, int cta, int part, uint64_t policy) {
  if (kIdsEarly || kv_l2_warm_uses_helpers(a))
    return;
  const size_t bytes = size_t(past_of(a) + kQ) * kD;
  const uint32_t nall = uint32_t(bytes / kKvWarmChunk);
  uint32_t per = (nall + uint32_t(kAttnCtas) - 1) / uint32_t(kAttnCtas);
  if (per > kKvWarmMaxChunks)
    per = kKvWarmMaxChunks;
#pragma unroll 1
  for (uint32_t j = uint32_t(part); j < per; j += 4) {
    const uint32_t g = uint32_t(cta) + uint32_t(kAttnCtas) * j;
    if (g >= nall)
      break;
    prefetch_l2_bulk_hint(a.cache + bytes - size_t(g + 1) * kKvWarmChunk, kKvWarmChunk, policy);
  }
}

__device__ __forceinline__ void kv_prefetch_selected(const MegaArgs &a, uint8_t *arena,
                                                     uint32_t epoch, int cta, int ptid,
                                                     uint64_t policy, int32_t *ids_s) {
  if (ptid >= kBlocksPerSplit)
    return;
  const SplitInfo si = split_info(a, cta);
  const int pg = si.split * kBlocksPerSplit + ptid;
  if (pg >= si.vis_blocks)
    return;
  int blk = pg;
  if (si.sparse) {
    const int C = si.vis_blocks;
    int fs_nb = 0, fs_lo = kTopK;
    const int nb = min(max(a.idx_force_begin, 0), C);
    int ne = max(C - max(a.idx_force_end, 0), 0);
    if (ne < nb)
      ne = nb;
    if (C - (ne - nb) <= kTopK) {
      fs_nb = nb;
      fs_lo = kTopK - (C - ne);
    }
    if (pg < fs_nb || pg >= fs_lo) {
      blk = pg < fs_nb ? pg : C - (kTopK - pg);
    } else {
      uint64_t lo, hi;
      if (C >= kLLSplitMinBlocks) {
        ld_rec(arena + arena::ll2_off(si.tok, pg), lo, hi);
        if (uint32_t(hi >> 32) != epoch)
          return;
        blk = int(uint32_t(lo));
      } else {
        const int pair = ptid >> 1;
        ld_rec(arena + arena::ll4_off(si.tok, si.split * 2 + (pair >> 1)), lo, hi);
        if (uint32_t(hi >> 32) != epoch)
          return;
        const uint32_t packed = (pair & 1) ? uint32_t(lo >> 32) : uint32_t(lo);
        blk = int((ptid & 1) ? (packed >> 16) : (packed & 0xffffu));
      }
      ids_s[ptid] = blk;
      atomicOr(reinterpret_cast<int *>(ids_s + kBlocksPerSplit), 1 << ptid);
    }
  }
  const int max_row = si.qpos - si.tok + kQ - 1;
  const int row0 = min((blk < 0 ? 0 : blk) * kBlockTokens, max_row);
  const int rows = min(kBlockTokens, max_row - row0 + 1);
  prefetch_l2_bulk_hint(a.cache + size_t(row0) * kD, uint32_t(rows) * kD, policy);
}

template <bool kIdsEarly>
__device__ __forceinline__ void produce_attn_kv(const MegaArgs &a, Producer &prod, uint8_t *arena,
                                                uint32_t epoch, int cta, int32_t *ids_s,
                                                const SplitInfo &si) {
  const int ptid = prod.ptid, pwarp = ptid >> 5, lane = ptid & 31;
  const bool active = split_active(si);
  const bool ll2 = si.sparse && si.vis_blocks >= kLLSplitMinBlocks;
  const uint32_t item = prod.item;
  const uint32_t slot = item & (kRingSlots - 1);
  const uint32_t full = prod.ring.full_s + slot * 8;
  const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
  const int P = si.qpos - si.tok;
  const int max_row = P + kQ - 1;
  int fs_nb = 0, fs_lo = kTopK;
  if (si.sparse) {
    const int C = si.vis_blocks;
    const int nb = min(max(a.idx_force_begin, 0), C);
    int ne = max(C - max(a.idx_force_end, 0), 0);
    if (ne < nb)
      ne = nb;
    if (C - (ne - nb) <= kTopK) {
      fs_nb = nb;
      fs_lo = kTopK - (C - ne);
    }
  }
  static_assert(size_t(kQ) * 4096 >= size_t(kBlockTokens) * kD,
                "the never-written Q8 arena image holds a zero KV panel");
  const auto copy_panel = [&](int p, int blk) {
    const int row0 = min((blk < 0 ? 0 : blk) * kBlockTokens, max_row);
    const int hist = min(max(P - row0, 0), kBlockTokens);
    if (hist > 0)
      bulk_g2s_hint(dst0 + uint32_t(p) * kKvPanelStride, a.cache + size_t(row0) * kD,
                    uint32_t(hist) * kD, full, prod.policy);
    if (hist < kBlockTokens)
      bulk_g2s_hint(dst0 + uint32_t(p) * kKvPanelStride + uint32_t(hist) * kD, arena + arena::kQ8,
                    uint32_t(kBlockTokens - hist) * kD, full, prod.policy);
  };
  const bool owner = ll2 ? lane < 2 : lane == 0;
  const int np = ll2 ? 1 : 2;
  const int p0 = ll2 ? 2 * pwarp + lane : 2 * pwarp;
  int id[2] = {0, 0};
  uint32_t known = 0u, issued = 0u;
  if (active) {
    mbar_wait(prod.ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
    if (ptid == 0)
      mbar_arrive_expect_tx(full, uint32_t(kBlocksPerSplit) * kBlockTokens * kD);
    else if (lane == 0)
      mbar_arrive(full);
    producer_sync();
    if (owner) {
      const uint32_t stash = uint32_t(ids_s[kBlocksPerSplit]);
      const uint32_t all = (1u << np) - 1u;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k >= np)
          break;
        const int p = p0 + k, pg = si.split * kBlocksPerSplit + p;
        if (!si.sparse) {
          id[k] = pg < si.vis_blocks ? pg : -1;
          known |= 1u << k;
        } else if (pg < fs_nb || pg >= fs_lo) {
          id[k] = pg < fs_nb ? pg : si.vis_blocks - (kTopK - pg);
          known |= 1u << k;
        } else if ((stash >> p) & 1u) {
          id[k] = ids_s[p];
          known |= 1u << k;
        }
      }
      if (known != all) {
        uint64_t lo, hi;
        if (ll2) {
          ld_rec(arena + arena::ll2_off(si.tok, si.split * kBlocksPerSplit + p0), lo, hi);
          if (uint32_t(hi >> 32) == epoch) {
            id[0] = int(uint32_t(lo));
            known = 1u;
          }
        } else {
          ld_rec(arena + arena::ll4_off(si.tok, si.split * 2 + (pwarp >> 1)), lo, hi);
          if (uint32_t(hi >> 32) == epoch) {
            const uint32_t packed = (pwarp & 1) ? uint32_t(lo >> 32) : uint32_t(lo);
            if (!(known & 1u))
              id[0] = int(packed & 0xffffu);
            if (!(known & 2u))
              id[1] = int(packed >> 16);
            known = 3u;
          }
        }
      }
      bool needk = false;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k >= np)
          break;
        if ((known >> k) & 1u) {
          const int p = p0 + k;
          ids_s[p] = id[k];
          copy_panel(p, id[k]);
          issued |= 1u << k;
          needk |= (id[k] < 0 ? 0 : id[k]) * kBlockTokens + kBlockTokens - 1 >= P;
        } else {
          needk = true;
        }
      }
      if (needk)
        atomicOr(reinterpret_cast<int *>(ids_s + kBlocksPerSplit + 1), 1);
    }
  }
  producer_sync();
  asm volatile("barrier.cta.arrive 4, %0;" ::"n"(kBlock) : "memory");
  if (!active) {
    ++prod.item;
    return;
  }
  if (owner) {
    if (ll2) {
      if (!(known & 1u)) {
        uint32_t w0, w1, w2;
        wait_rec(arena + arena::ll2_off(si.tok, si.split * kBlocksPerSplit + p0), epoch, w0, w1,
                 w2);
        id[0] = int(w0);
        ids_s[p0] = id[0];
      }
    } else if (known != 3u) {
      uint32_t w0, w1, w2;
      wait_rec(arena + arena::ll4_off(si.tok, si.split * 2 + (pwarp >> 1)), epoch, w0, w1, w2);
      const uint32_t packed = (pwarp & 1) ? w1 : w0;
      if (!(known & 1u)) {
        id[0] = int(packed & 0xffffu);
        ids_s[p0] = id[0];
      }
      if (!(known & 2u)) {
        id[1] = int(packed >> 16);
        ids_s[p0 + 1] = id[1];
      }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (k < np && !((issued >> k) & 1u))
        copy_panel(p0 + k, id[k]);
  } else if (si.sparse && lane == (ll2 ? 2 : 1)) {
    kv_l2_warm<kIdsEarly>(a, cta, pwarp, prod.policy);
  }
  asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kBlock) : "memory");
  prod.item += 1;
}

template <bool kIdsEarly>
__device__ __forceinline__ void produce_attn(const MegaArgs &a, Producer &prod, uint8_t *arena,
                                             uint32_t epoch, int cta, int32_t *ids_s,
                                             const SplitInfo &psi) {
  produce_attn_kv<kIdsEarly>(a, prod, arena, epoch, cta, ids_s, psi);
}

__device__ __forceinline__ void softmax_prod_head(const float *score, uint32_t p8_s, float *stat_s,
                                                  const bool (&sv)[4], int h, int lane, float c) {
  float s[4];
  float m = -INFINITY;
  const float *score_quad = score + uint32_t(lane) * kAScoreKeyStride + 4 * h;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s[i] = sv[i] ? score_quad[i] : -INFINITY;
    m = fmaxf(m, s[i]);
  }
  m = warp_max(m);
  const float mc = __fmul_rn(m, c);
  float l = 0.f;
  float p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = 0.f;
    if (s[i] != -INFINITY)
      p[i] = a4_exp2(__fsub_rn(__fmul_rn(s[i], c), mc));
    l += p[i];
  }

  const uint32_t bytes = e4m3x2_from_f32(p[0], p[1]) | (e4m3x2_from_f32(p[2], p[3]) << 16);
  l = warp_sum(l);
  const uint32_t pdst =
      p8_s + uint32_t(h & 7) * kAP8PairStride + uint32_t(lane) * 8u + uint32_t(h >> 3) * 4u;
  sts_u32(pdst, bytes);
  if (lane == 0) {
    const bool live = l >= 0.5f;
    const float lse = live ? __fadd_rn(mc, log2f(l)) : -INFINITY;
    stat_s[h] = live ? __frcp_rn(l) : 0.f;
    stat_s[kAStatLse + h] =
        lse; // carried in word 2 of every PV record of this head (pv12_compute_store)
  }
}

__device__ __forceinline__ void produce_softmax_head8(const MegaArgs &a, uint8_t *smem,
                                                      const SplitInfo &si, const int32_t *ids_s,
                                                      int lane) {
  if (!split_active(si))
    return;
  const float *score = reinterpret_cast<const float *>(smem + kAScoreOff);
  const uint32_t p8_s = smem_u32(smem + kAP8Off);
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  const int qpos = si.qpos;
  const float c = __fmul_rn(a.softmax_scale, 1.4426950408889634f);

  named_sync(10, 9 * 32);
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = ids_s[slot & 7];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_head(score, p8_s, stat_s, sv, 8, lane, c);
}

__device__ __forceinline__ void pv12_compute_store(int H, uint32_t kv_s, uint32_t p8_s,
                                                   const float *stat_s, uint8_t *prec,
                                                   int global_warp, int lane, uint32_t epoch) {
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
  const int g8 = lane >> 2;
  const float inv_lo = stat_s[g8], inv_hi = stat_s[g8 + 8];
  const uint32_t rec = uint32_t(global_warp * 4 + (lane & 3)) * 16u;
  // word 2 = the head's split lse (the COMBINE reads it from the PV records it polls)
  if (g8 < H)
    st_rec_gpu(prec + size_t(g8) * (arena::kAttnRecPerHead * 16) + rec,
               pack_bf16x2(__fmul_rn(o[0][0], inv_lo), __fmul_rn(o[0][1], inv_lo)),
               pack_bf16x2(__fmul_rn(o[1][0], inv_lo), __fmul_rn(o[1][1], inv_lo)),
               __float_as_uint(stat_s[kAStatLse + g8]), epoch);
  if (g8 + 8 < H)
    st_rec_gpu(prec + size_t(g8 + 8) * (arena::kAttnRecPerHead * 16) + rec,
               pack_bf16x2(__fmul_rn(o[0][2], inv_hi), __fmul_rn(o[0][3], inv_hi)),
               pack_bf16x2(__fmul_rn(o[1][2], inv_hi), __fmul_rn(o[1][3], inv_hi)),
               __float_as_uint(stat_s[kAStatLse + g8 + 8]), epoch);
}

__device__ __forceinline__ void produce_pv12(const MegaArgs &a, Producer &prod, uint8_t *smem,
                                             uint8_t *arena, const SplitInfo &si, int lane,
                                             int pwarp, uint32_t epoch, int H) {
  if (!split_active(si))
    return;
  const uint32_t item = prod.item - 1u;
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.full_s + slot * 8u, (item >> 2) & 1u);
  const uint32_t kv_s = prod.ring.ring_s + slot * kRingSlotBytes;
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  const uint32_t p8_s = smem_u32(smem + kAP8Off);
  const float *stat_s = reinterpret_cast<const float *>(smem + kAStatsOff);
  pv12_compute_store(H, kv_s, p8_s, stat_s, arena + arena::attn_rec_off(si.tok, si.split, 0),
                     kConsumerWarps + pwarp, lane, epoch);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
}

__device__ __forceinline__ void op_attn(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                        uint8_t *arena, uint32_t epoch, int cta, int tid, int lane,
                                        int warp, const int32_t *ids_s, int H) {
  const SplitInfo si = split_info(a, cta);
  float *score = reinterpret_cast<float *>(smem + kAScoreOff);
  uint8_t *p8 = smem + kAP8Off;
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  const uint32_t q8_s = smem_u32(smem + kAQ8Off);
  const uint32_t p8_s = smem_u32(p8);

  static_assert(kConsumerThreads * 16 == (kD / 32) * kFragBytes,
                "consumer threads zero the Q8 tile (padding heads stay zero)");
  *reinterpret_cast<uint4 *>(smem + kAQ8Off + tid * 16) = make_uint4(0u, 0u, 0u, 0u);
  asm volatile("barrier.cta.sync 4, %0;" ::"n"(kBlock) : "memory");
  if (!split_active(si)) {

    cons.skip_release();
    // An empty split publishes no PV records; every COMBINE derives the same activity test from the
    // call's history length and substitutes the record an empty split carried (words 0 / 1 = 0, lse
    // = -inf).
    return;
  }
  uint2 kq = make_uint2(0u, 0u);
  int kj = -1;
  static_assert(kMaxHeads * 32 <= 2 * kConsumerThreads && kQ * 32 <= kConsumerThreads,
                "two Q8 records and one K-row record per consumer thread");
  const int nq = H * 32, nk = ids_s[kBlocksPerSplit + 1] != 0 ? (si.tok + 1) * 32 : 0;
  const bool v0 = tid < nq, v1 = tid + kConsumerThreads < nq, vk = tid < nk;
  const uint8_t *qa0 = arena + arena::q8_rec_off(si.tok, tid >> 5, lane);
  const uint8_t *qa1 = arena + arena::q8_rec_off(si.tok, (tid + kConsumerThreads) >> 5, lane);
  const uint8_t *ka = arena + arena::k8_rec_off(tid >> 5, lane);
  uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0, klo = 0, khi = 0;
  if (v0)
    ld_rec_gpu(qa0, lo0, hi0);
  if (v1)
    ld_rec_gpu(qa1, lo1, hi1);
  if (vk)
    ld_rec_gpu(ka, klo, khi);
  for (;;) {
    const bool m0 = v0 && uint32_t(hi0 >> 32) != epoch, m1 = v1 && uint32_t(hi1 >> 32) != epoch,
               mk = vk && uint32_t(khi >> 32) != epoch;
    if (!(m0 || m1 || mk))
      break;
    if (m0)
      ld_rec_gpu(qa0, lo0, hi0);
    if (m1)
      ld_rec_gpu(qa1, lo1, hi1);
    if (mk)
      ld_rec_gpu(ka, klo, khi);
  }
  const uint32_t qb = q8_s + uint32_t(lane >> 2) * kFragBytes;
  const int k0 = (lane & 3) * 8;
  if (v0) {
    sts_u32(qb + frag_byte(tid >> 5, k0), uint32_t(lo0));
    sts_u32(qb + frag_byte(tid >> 5, k0 + 4), uint32_t(lo0 >> 32));
  }
  if (v1) {
    sts_u32(qb + frag_byte((tid + kConsumerThreads) >> 5, k0), uint32_t(lo1));
    sts_u32(qb + frag_byte((tid + kConsumerThreads) >> 5, k0 + 4), uint32_t(lo1 >> 32));
  }
  if (vk) {
    kq = make_uint2(uint32_t(klo), uint32_t(klo >> 32));
    kj = tid >> 5;
  }

  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kBlock) : "memory");

  const uint32_t item0 = cons.item;

  uint4 aq[kD / 32];
#pragma unroll
  for (int g = 0; g < kD / 32; ++g)
    aq[g] = lds_128(q8_s + g * kFragBytes + lane * 16);
  const uint32_t kv_s = cons.acquire();
  cons.skip_release();
  if (ids_s[kBlocksPerSplit + 1] != 0) {
    if (kj >= 0) {
      const int P = si.qpos - si.tok;
#pragma unroll
      for (int p = 0; p < kBlocksPerSplit; ++p) {
        const int b = ids_s[p];
        const int r = P + kj - min((b < 0 ? 0 : b) * kBlockTokens, P + kQ - 1);
        if (r >= 0 && r < kBlockTokens)
          sts_64(kv_s + uint32_t(p) * kKvPanelStride + uint32_t(r) * kD + uint32_t(lane) * 8u, kq);
      }
    }
    consumer_sync();
  }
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

  const float c = __fmul_rn(a.softmax_scale, 1.4426950408889634f);
  const int qpos = si.qpos;

  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = ids_s[slot & 7];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_head(score, p8_s, stat_s, sv, warp, lane, c);

  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  pv12_compute_store(H, kv_s, p8_s, stat_s, arena + arena::attn_rec_off(si.tok, si.split, 0), warp,
                     lane, epoch);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");

  const uint32_t slot0 = item0 & (kRingSlots - 1);
  __syncwarp();
  if (lane == 0)
    mbar_arrive_count(cons.ring.empty_s + slot0 * 8, 32);
}

__device__ __forceinline__ void op_combine(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                           uint32_t epoch, int cta, int tid, int lane, int warp,
                                           int past, int H) {
  const int t = cta / H, h = cta - t * H;
  if (warp >= 6)
    return;

  float part[kSplits];
  float lse_rec = -INFINITY;
  float wl = 0.f;
      const int d = warp * 32 + lane;
      constexpr size_t kSplitStride = size_t(kMaxHeads) * arena::kAttnRecPerHead * 16;
      const uint8_t *rb =
          arena + arena::attn_rec_off(t, 0, h) + size_t((d >> 4) * 4 + ((d & 7) >> 1)) * 16;
      // The 16 splits' PV records only (each carries its split's lse for this head in word 2): one
      // tag-checked poll of the pending records. Active splits from split_act_mask, the same
      // function the attention CTAs use to skip an inactive split; an inactive split's record
      // registers are preset to what its empty records held (tag = this call's epoch).
      const uint32_t act = split_act_mask(past + t);
      uint64_t lo[kSplits], hi[kSplits];
#pragma unroll
      for (int s = 0; s < kSplits; ++s) {
        lo[s] = 0u;
        hi[s] = (uint64_t(epoch) << 32) | __float_as_uint(-INFINITY);
        if ((act >> s) & 1u)
          ld_rec_gpu(rb + s * kSplitStride, lo[s], hi[s]);
      }
      for (;;) {
        uint32_t miss = 0u;
#pragma unroll
        for (int s = 0; s < kSplits; ++s)
          miss |= uint32_t(uint32_t(hi[s] >> 32) != epoch) << s;
        if (!miss)
          break;
#pragma unroll
        for (int s = 0; s < kSplits; ++s)
          if ((miss >> s) & 1u)
            ld_rec_gpu(rb + s * kSplitStride, lo[s], hi[s]);
      }
#pragma unroll
      for (int s = 0; s < kSplits; ++s)
        if (lane == s)
          lse_rec = __uint_as_float(uint32_t(hi[s]));
      {
        const float M = warp_max(lse_rec);
        float w = 0.f;
        if (lane < kSplits && lse_rec != -INFINITY)
          w = a4_exp2(__fsub_rn(lse_rec, M));
        // warp_sum's xor butterfly without its offset-16 level: lanes 16..31 hold w = +0, so that
        // level only adds +0 to the non-negative w of lanes 0..15 (exact); offsets 8..1 then form
        // the same sums in the same order on lanes 0..15, the only lanes whose W is used (wl = 0 on
        // lanes
        // >= 16 either way).
        float W = w;
#pragma unroll
        for (int o = kSplits / 2; o; o >>= 1)
          W = __fadd_rn(W, __shfl_xor_sync(0xffffffffu, W, o));
        wl = (lane < kSplits && W > 0.f) ? __fdiv_rn(w, W) : 0.f;
      }
#pragma unroll
      for (int s = 0; s < kSplits; ++s) {
        const uint32_t w = (d & 8) ? uint32_t(lo[s] >> 32) : uint32_t(lo[s]);
        part[s] = bf16_bits_to_f32((d & 1) ? (w >> 16) : (w & 0xffffu));
      }

      if (warp < 6) {
        const int d = warp * 32 + lane;
        float acc = 0.f;

#pragma unroll
        for (int s = 0; s < kSplits; ++s)
          acc = fmaf(__shfl_sync(0xffffffffu, wl, s), part[s], acc);
        const float v = round_bf16(acc);
        const float amax = warp_max(fabsf(v));
        int e;
        e = mx_exponent_bf16_value(amax);
        const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
        const int g = h * 6 + warp;
        const uint32_t se = uint32_t(mx_scale_byte(e)), s16 = se ? se << 7 : 0x0040u;
        uint32_t wq = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          wq |= (__shfl_sync(0xffffffffu, pb, (lane & ~3) + j) & 0xffu) << (8 * j);
        const uint32_t whi = __shfl_sync(0xffffffffu, wq, (lane + 16) & 31);
        if (lane < 16 && (lane & 3) == 0)
          st_rec_gpu(arena + arena::kORec + ((size_t(g) * kQ + t) * 4 + (lane >> 2)) * 16, wq, whi,
                     s16, epoch);
      }
}

constexpr int kOprojHelperCtas = 36;
constexpr int kOprojEnd = kOprojCtas + kOprojHelperCtas;
constexpr int kOprojProdTailBase = kOprojEnd;
constexpr int kOprojProdEnd = kGrid;
constexpr int kOprojProdRegularHelpers = kOprojHelperCtas - 4;
constexpr int kOprojProdStridedHelpers = kOprojHelperCtas - kOprojProdRegularHelpers;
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

__device__ __forceinline__ void produce_oproj_pages(const MegaArgs &a, Producer &prod, int cta,
                                                    int H) {
  const uint32_t pb = oproj_page_bytes(H);
#pragma unroll 1
  for (int item = 0; item < oproj_items(cta); ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}

__device__ __forceinline__ void o_rec_issue(const uint8_t *arena, int g0, bool seventh, int lane,
                                            uint64_t (&lo)[7], uint64_t (&hi)[7]) {
  const uint8_t *rb = arena + arena::kORec + size_t(lane) * 16;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    lo[i] = 0;
    hi[i] = 0;
    if (i < 6 || seventh)
      ld_rec_gpu(rb + size_t(g0 + i) * 512, lo[i], hi[i]);
  }
}
__device__ __forceinline__ void o_operands_rec(const uint8_t *arena, uint32_t epoch, int g0,
                                               bool seventh, int lane, uint64_t (&lo)[7],
                                               uint64_t (&hi)[7], uint32_t (&b0)[7],
                                               uint32_t (&b1)[7], float (&sb_lo)[7],
                                               float (&sb_hi)[7]) {
  const uint8_t *rb = arena + arena::kORec + size_t(lane) * 16;
  bool all = true;
#pragma unroll
  for (int i = 0; i < 7; ++i)
    if (i < 6 || seventh)
      all = all && uint32_t(hi[i] >> 32) == epoch;
  const bool gate = (lane & 3) == 0;
  if (!__all_sync(0xffffffffu, all))
    while (__any_sync(0xffffffffu, gate && uint32_t(hi[0] >> 32) != epoch)) {
      __nanosleep(32);
      if (gate && uint32_t(hi[0] >> 32) != epoch)
        ld_rec_gpu(rb + size_t(g0) * 512, lo[0], hi[0]);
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
        ld_rec_gpu(rb + size_t(g0 + i) * 512, lo[i], hi[i]);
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

__device__ __forceinline__ void op_oproj_tail(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                              uint8_t *arena, uint32_t epoch, int cta, int tid,
                                              int lane, int warp, int H) {
  const int G = oproj_groups(H);
  const int g0 = H == 9 ? (warp < 6 ? warp * 7 : 42 + (warp - 6) * 6) : warp * 6;
  const bool has_seventh = H == 9 && warp < 6;
  const uint32_t scale_off = page_scale_off(1, G);
  uint64_t olo[7], ohi[7];
  o_rec_issue(arena, g0, has_seventh, lane, olo, ohi);
  const uint32_t page_s = cons.acquire();
  uint32_t b0[7], b1[7];
  float sb_lo[7], sb_hi[7];
  o_operands_rec(arena, epoch, g0, has_seventh, lane, olo, ohi, b0, b1, sb_lo, sb_hi);
  float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    if (i < 6 || has_seventh) {
      const int g = g0 + i;
      const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi;
      wt_scale_pair_bf(page_s, scale_off, g, lane, sa_lo, sa_hi);
      float d[4];
      qmma_zero(d, aw, b0[i], b1[i]);
      ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo[i], sb_hi[i]);
    }
  }
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);
  store_partial(fold, kOprojFoldPitch, warp, 3, lane, run);
  consumer_sync();

  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  static_assert(kQ == kConsumerWarps && kHelperRecords <= 32,
                "one tail warp per token's RS records");
  if (lane < kHelperRecords) {
    const int t = warp;
    const int rec_local = lane;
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

constexpr int kOprojPrefixItems = 3;
__device__ __forceinline__ void produce_oproj_prefix(const MegaArgs &a, Producer &prod, int cta,
                                                     int H) {
  const uint32_t pb = oproj_page_bytes(H);
#pragma unroll 1
  for (int item = 0; item < kOprojPrefixItems; ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}

__device__ __forceinline__ void op_oproj(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                         uint8_t *arena, uint32_t epoch, int cta, int tid, int lane,
                                         int warp, int H) {
  const int G = oproj_groups(H);

  const int g0 = H == 9 ? (warp < 6 ? warp * 7 : 42 + (warp - 6) * 6) : warp * 6;
  const bool has_seventh = H == 9 && warp < 6;
  uint64_t olo[7], ohi[7];
  o_rec_issue(arena, g0, has_seventh, lane, olo, ohi);
  const uint32_t scale_off = page_scale_off(1, G);
  int nitems = oproj_items(cta);

  const bool split = cta < kAttnCtas;
  Consumer wo{cons.ring, split ? cons.item - uint32_t(kOprojPrefixItems + 1) : cons.item};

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
      wo.release(lane);
    else
      wo.skip_release();
  }

  const uint8_t *act = arena + arena::kOPayload;
  uint32_t b0[7], b1[7];
  float sb_lo[7], sb_hi[7];
  o_operands_rec(arena, epoch, g0, has_seventh, lane, olo, ohi, b0, b1, sb_lo, sb_hi);
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);

  constexpr int kFoldPitch = kOprojFoldPitch;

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
    ia_scaled_accumulate_quad(run0, d0, sa0_lo, sa0_hi, sb_lo[i], sb_hi[i]);
    ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo[i], sb_hi[i]);
    ia_scaled_accumulate_quad(run2, d2, sa2_lo, sa2_hi, sb_lo[i], sb_hi[i]);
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
    ia_scaled_accumulate_quad(run0, d0, sa0_lo, sa0_hi, sb_lo[6], sb_hi[6]);
    ia_scaled_accumulate_quad(run1, d1, sa1_lo, sa1_hi, sb_lo[6], sb_hi[6]);
    ia_scaled_accumulate_quad(run2, d2, sa2_lo, sa2_hi, sb_lo[6], sb_hi[6]);
  }
  store_partial(fold, kFoldPitch, warp, 0, lane, run0);
  store_partial(fold, kFoldPitch, warp, 1, lane, run1);
  store_partial(fold, kFoldPitch, warp, 2, lane, run2);

#pragma unroll 1
  for (int item = kSnapshotItems; item < nitems; ++item) {
    if (split && item == kOprojPrefixItems)
      wo.skip_release();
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
      ia_scaled_accumulate_quad(next, d, sa_lo, sa_hi, sb_lo[i], sb_hi[i]);
    }
    if (has_seventh) {
      const int g = g0 + 6;
      const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      float sa_lo, sa_hi;
      wt_scale_pair_bf(page_s, scale_off, g, lane, sa_lo, sa_hi);
      float d[4];
      qmma_zero(d, aw, b0[6], b1[6]);
      ia_scaled_accumulate_quad(next, d, sa_lo, sa_hi, sb_lo[6], sb_hi[6]);
    }
    wo.skip_release();
    store_partial(fold, kFoldPitch, warp, item, lane, next);
  }
  consumer_sync();

  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  int chunk = -1, t = 0, rec = 0, r = 0, row_end = 0;
  if (cta < kOprojCtas) {
    int nrec = kMainRecords;
    static_assert(kQ == kConsumerWarps && kAttnRsRecPerTok <= 32,
                  "one OPROJ warp per token's RS records");
    if (lane < nrec) {
      t = warp;
      rec = lane;
      r = kAttnRsRecElems * rec;
      chunk = cta;
      row_end = nitems * 16;
    }
  } else if (lane < nitems * kHelperRecords) {
    static_assert(4 * kHelperRecords <= 32,
                  "one helper warp per token's RS records (at most four items)");
    const int item = lane / kHelperRecords;
    t = warp;
    const int rec_local = lane - item * kHelperRecords;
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
} // namespace m3ia
