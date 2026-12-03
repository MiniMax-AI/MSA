#pragma once
#include "ia_m3_collective.cuh"
#include "ia_m3_mma.cuh"
#include "ia_m3_proj.cuh"
#include "ia_m3_quant.cuh"
#include "ia_m3_ring.cuh"

namespace m3ia {
namespace attn {

__device__ __forceinline__ float2 attn_pair_fma(float a0, float a1, float b0, float b1, float c0, float c1) {
  float2 out;
  asm volatile("{ .reg .b64 a, b, c, d;\n\t"
               "mov.b64 a, {%2, %3};\n\t"
               "mov.b64 b, {%4, %5};\n\t"
               "mov.b64 c, {%6, %7};\n\t"
               "fma.rn.f32x2 d, a, b, c;\n\t"
               "mov.b64 {%0, %1}, d; }"
               : "=f"(out.x), "=f"(out.y)
               : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1));
  return out;
}

__device__ __forceinline__ void oproj_pair_mxfma(float (&run)[4], const float (&dot)[4], float sa_lo, float sa_hi,
                                                 float sb) {
  float lo, hi;
  asm volatile("{ .reg .b64 a, w, x, s, c, d;\n\t"
               "mov.b64 a, {%2, %3};\n\t"
               "mov.b64 w, {%4, %5};\n\t"
               "mov.b64 x, {%6, %6};\n\t"
               "mov.b64 c, {%7, %8};\n\t"
               "mul.rn.f32x2 s, w, x;\n\t"
               "fma.rn.f32x2 d, a, s, c;\n\t"
               "mov.b64 {%0, %1}, d; }"
               : "=f"(lo), "=f"(hi)
               : "f"(dot[0]), "f"(dot[2]), "f"(sa_lo), "f"(sa_hi), "f"(sb), "f"(run[0]), "f"(run[2]));
  run[0] = lo;
  run[2] = hi;
}

__device__ __forceinline__ int proj_ctas(int H) { return 64 + 14 * (H - 3); }
// The attention-input publish NORM CTA: no PROJ role at up to nine heads per rank (proj_ctas(9) = 148).
constexpr int kPubNormCta = kGrid - 1;
static_assert(64 + 14 * (9 - 3) <= kPubNormCta, "the publish NORM CTA has no PROJ role");
constexpr int kSplits = 16;
constexpr int kAttnCtas = kQ * kSplits;
constexpr int kAttnProdCtas = 3 * kAttnCtas;

constexpr int kKeysPerSplit = 128;
constexpr int kBlocksPerSplit = 8;
constexpr int kGatherBase = 120;
constexpr int kGather2Base = 144;
constexpr int kGather3Base = 112;
constexpr int kGather4Base = 136;
static_assert(kGatherBase + kQ <= kGather4Base && kGather4Base + kQ <= kGather2Base && kGather2Base + kQ <= kGrid &&
                  kGather3Base + kQ <= kGatherBase,
              "four disjoint gather cohorts fit the 152-CTA grid");

constexpr bool q8_pair_layout_ok() {
  for (int w = 0; w < 8; ++w)
    for (int q = 0; q < 4; ++q) {
      const int k0 = q * 8;
      const uint32_t a = frag_byte(w, k0);
      if (frag_byte(w + 8, k0) != a + 4u || frag_byte(w, k0 + 4) != a + 16u || frag_byte(w + 8, k0 + 4) != a + 20u ||
          (a & 7u) != 0u)
        return false;
    }
  return true;
}
static_assert(q8_pair_layout_ok(), "BQ: Q8 staging words of heads w / w + 8 are 8-byte pairs");

constexpr uint32_t kAQ8Off = 0;
constexpr uint32_t kAIdsOff = 4096;
constexpr uint32_t kAScoreOff = 4224;
constexpr uint32_t kAScoreStride = 132;

constexpr uint32_t kAScoreKeyStride = 65;
static_assert(32 * kAScoreKeyStride <= 16 * kAScoreStride,
              "key-major score image fits the score region");
constexpr uint32_t kAP8Stride = 144;

constexpr uint32_t kAP8PairStride = 320;
constexpr uint32_t kAP8Off = kAScoreOff + 16 * kAScoreStride * 4;
constexpr uint32_t kAP8Bytes = 8 * kAP8PairStride;
static_assert(kAP8Bytes >= 16 * kAP8Stride && kAP8PairStride % 16 == 0,
              "P8 storage covers both images and aligns every fragment");
constexpr uint32_t kAStatsOff = kAP8Off + kAP8Bytes;

constexpr uint32_t kAVtOff = (kAStatsOff + 128 + 127) & ~127u;
constexpr uint32_t kAVtStride = 144;
constexpr uint32_t kAPartOff = kAVtOff + 192 * kAVtStride;
constexpr uint32_t kAEnd = kAPartOff + 16 * 192 * 4;
static_assert(kAEnd <= kOpScratchBytes, "attention scratch fits");

constexpr uint32_t kKvPanelStride = kBlockTokens * kD + 16;
static_assert(kBlocksPerSplit * kKvPanelStride <= kRingSlotBytes, "8 KV block panels fit one ring slot");

constexpr uint32_t kOActOff = 0;
constexpr uint32_t kOScaleOff = kMmaTok * (1728 + 16);
constexpr uint32_t kOFoldOff = (kOScaleOff + 54 * kMmaTok + 127) & ~127u;
constexpr int kOprojFoldPitch = 68;
constexpr uint32_t kORowsOff = kOFoldOff + kConsumerWarps * kMmaTok * kOprojFoldPitch * 4;
static_assert(kORowsOff + kMmaTok * 64 * 4 <= kOpScratchBytes, "oproj scratch fits");
static_assert(kOFoldOff + kConsumerWarps * kOprojFoldPitch * 4 <= kORowsOff,
              "Q=1 compact oproj fold fits inside the eight-token fold slab");


constexpr int kQkGroups = kProjPageK / 32;
__device__ __forceinline__ int qk_head_of_cta(int cta) { return cta < 64 ? (cta >> 4) : 4 + (cta - 64) / 14; }
__device__ __forceinline__ int qk_head_base(int h) { return h < 4 ? 16 * h : 64 + 14 * (h - 4); }
__device__ __forceinline__ int qk_pair_begin(int h, int local_cta) {
  return h < 4 ? (local_cta * 7) / 2 : 4 * local_cta;
}
__device__ __forceinline__ int qk_pair_end(int h, int local_cta) {
  return h < 4 ? ((local_cta + 1) * 7) / 2 : 4 * (local_cta + 1);
}
__device__ __forceinline__ int qk_pair_first_cta(int h, int pair) { return h < 4 ? 2 * pair : (7 * pair) / 4; }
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
__device__ __forceinline__ uint32_t qk_head_arrivals(int h) { return h < 4 ? 16u : 14u; }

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
      bulk_g2s_hint(dst + kQkPageBytes, qk_pages + size_t(page1) * kQkPageBytes, kQkPageBytes, full, prod.policy);
    } else if ((prod.ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++prod.item;
  }
}

template <bool kPrivateScaleSidecar>
__device__ __forceinline__ void qk_mx_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off, int g,
                                            uint32_t act_s, uint32_t act_stride, uint32_t scl_s, int act_group,
                                            int lane, float (&run0)[4], float (&run1)[4]) {
  const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
  const uint4 a0 = lds_128(page0_s + off), a1 = lds_128(page1_s + off);
  uint32_t b0, b1;
  act_frag(act_s, act_stride, uint32_t(act_group) * 32u, lane, b0, b1);
  float sa0_lo, sa0_hi, sa1_lo, sa1_hi, sb_lo, sb_hi;
  wt_scale_pair(page0_s, scale_off, g, lane, sa0_lo, sa0_hi);
  wt_scale_pair(page1_s, scale_off, g, lane, sa1_lo, sa1_hi);
  if constexpr (kPrivateScaleSidecar) {

    sb_lo = __uint_as_float(lds_u32(scl_s + uint32_t(act_group) * kMmaTok + proj::kPrivateScaleF32Off));
    sb_hi = sb_lo;
  } else {
    act_scale_pair(scl_s, act_group, lane, sb_lo, sb_hi);
  }
  float d0[4], d1[4];
  qmma_zero(d0, a0, b0, b1);
  qmma_zero(d1, a1, b0, b1);
  run0[0] = fmaf(d0[0], sa0_lo * sb_lo, run0[0]);
  run0[1] = fmaf(d0[1], sa0_lo * sb_hi, run0[1]);
  run0[2] = fmaf(d0[2], sa0_hi * sb_lo, run0[2]);
  run0[3] = fmaf(d0[3], sa0_hi * sb_hi, run0[3]);
  run1[0] = fmaf(d1[0], sa1_lo * sb_lo, run1[0]);
  run1[1] = fmaf(d1[1], sa1_lo * sb_hi, run1[1]);
  run1[2] = fmaf(d1[2], sa1_hi * sb_lo, run1[2]);
  run1[3] = fmaf(d1[3], sa1_hi * sb_hi, run1[3]);
}

__device__ __forceinline__ void qk_mx_quartet_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off,
                                                    uint32_t act_s, uint32_t scl_s, int page_group, int lane, int warp,
                                                    float (&run0)[4], float (&run1)[4]) {
  float dots0[4][4], dots1[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int g = warp * 4 + i;
    const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
    const uint32_t bp = act_s + uint32_t(page_group + g) * 32u + uint32_t(lane & 3) * 4u;
    const uint32_t b0 = lds_u32(bp), b1 = lds_u32(bp + 16u);
    const uint4 a0 = lds_128(page0_s + off), a1 = lds_128(page1_s + off);
    qmma_zero(dots0[i], a0, b0, b1);
    qmma_zero(dots1[i], a1, b0, b1);
  }
  const int g = warp * 4 + (lane & 3);
  float sa0_lo, sa0_hi, sa1_lo, sa1_hi;
  wt_scale_pair(page0_s, scale_off, g, lane, sa0_lo, sa0_hi);
  wt_scale_pair(page1_s, scale_off, g, lane, sa1_lo, sa1_hi);
  const float sb = __uint_as_float(lds_u32(scl_s + uint32_t(page_group + g) * kMmaTok + proj::kPrivateScaleF32Off));
  float selected0[4] = {0.f, 0.f, 0.f, 0.f};
  float selected1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; j += 2) {
    const float d0a = (lane & 1) ? dots0[1][j] : dots0[0][j];
    const float d0b = (lane & 1) ? dots0[3][j] : dots0[2][j];
    const float d1a = (lane & 1) ? dots1[1][j] : dots1[0][j];
    const float d1b = (lane & 1) ? dots1[3][j] : dots1[2][j];
    selected0[j] = (lane & 2) ? d0b : d0a;
    selected1[j] = (lane & 2) ? d1b : d1a;
  }

  oproj_pair_mxfma(run0, selected0, sa0_lo, sa0_hi, sb);
  oproj_pair_mxfma(run1, selected1, sa1_lo, sa1_hi, sb);
}

__device__ __forceinline__ void qk_quartet_fold(float (&run0)[4], float (&run1)[4]) {
#pragma unroll
  for (int off = 2; off > 0; off >>= 1) {
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      run0[j] = __fadd_rn(run0[j], __shfl_down_sync(0xffffffffu, run0[j], off, 4));
      run1[j] = __fadd_rn(run1[j], __shfl_down_sync(0xffffffffu, run1[j], off, 4));
    }
  }
}


constexpr size_t kQkPartRecOff = arena::kAttnPart + 0x10000;
static_assert(kQ == 1 && kQkPartRecOff >= arena::kQkPart + size_t(160) * 3 * 16 * 4 &&
                  kQkPartRecOff + size_t(160) * 3 * 16 * 8 <= arena::kAttnPart + 0x40000,
              "projection partial records fit the attention-owned kAttnPart slack");
// Layout [head][slot][row pair q][QKFIN lane][2]: QKFIN lane L = 2 * (tile % 16) + row / 8 reads rows 2q, 2q + 1 of
// its half-tile with one 16-B access, so one v2.b64 poll instruction of the warp covers 512 contiguous bytes.
__host__ __device__ constexpr size_t qk_part_rec_off(int head, int slot, int q, int lane) {
  return kQkPartRecOff + ((size_t(head * 3 + slot) * 4 + size_t(q)) * 32 + size_t(lane)) * 16;
}
__device__ __forceinline__ void qk_part_rec_store(uint8_t *arena, int tile, int slot, int row, float v,
                                                  uint32_t epoch) {
  const uint64_t r = uint64_t(__float_as_uint(v)) | (uint64_t(epoch) << 32);
  uint8_t *p = arena + qk_part_rec_off(tile >> 4, slot, (row & 7) >> 1, 2 * (tile & 15) + (row >> 3)) + (row & 1) * 8;
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(r) : "memory");
}
static_assert(qk_part_rec_off(10, 0, 0, 0) == kQkPartRecOff + size_t(160) * 3 * 16 * 8,
              "the transposed partial records cover the same 61440-byte region");

constexpr size_t kQ8RecOff = arena::kQ8 + 0x4000;
constexpr size_t kK8RecOff = arena::kQ8 + 0x6000;
// Q8 records in 3 copies (copy c read by the attention CTAs of value third c, 16 pollers per line instead of 48);
// copies 1..2 sit in the attention-only kQ8 slack above the K8 record.
constexpr int kQ8RecCopies = 3;
constexpr size_t kQ8RecCopyBase = arena::kQ8 + 0x8000;
constexpr size_t kQ8RecCopyBytes = 16 * 32 * 16;
__host__ __device__ constexpr size_t q8_rec_off(int c) {
  return c == 0 ? kQ8RecOff : kQ8RecCopyBase + size_t(c - 1) * kQ8RecCopyBytes;
}
static_assert(kQ == 1 && kQ8RecOff >= arena::kQ8 + 4096 && kQ8RecOff + kQ8RecCopyBytes <= kK8RecOff &&
                  kK8RecOff + 32 * 16 <= kQ8RecCopyBase && q8_rec_off(kQ8RecCopies - 1) + kQ8RecCopyBytes <= arena::kLLInbox,
              "QKFIN handoff records fit the attention-owned kQ8 slack");
static_assert(kAttnProdCtas == kQ8RecCopies * kAttnCtas, "one Q8 record copy per attention value third");

template <bool kRec>

__device__ __forceinline__ void qk_flush2(uint8_t *smem, uint8_t *arena, int tile0, int slot0, int tile1, int slot1,
                                          int tid, int lane, int warp, const float (&run0)[4], const float (&run1)[4],
                                          uint32_t epoch) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  store_partial(fold, 32, warp, 0, lane, run0);
  store_partial(fold, 32, warp, 1, lane, run1);
  consumer_sync();
  const int tok = tid >> 5, row = tid & 31;
  const int tile = row < 16 ? tile0 : tile1;
  const int slot = row < 16 ? slot0 : slot1;
  float *dst = reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
  if (tok < kQ) {
    const float v = fold_partials(fold, 32, tok, row);
    if constexpr (kRec)
      qk_part_rec_store(arena, tile, slot, row & 15, v, epoch);
    else
      dst[tok * 16 + (row & 15)] = v;
  }

  if constexpr (!kRec)
    consumer_sync();
}

static_assert(proj::kFoldOff + kConsumerWarps * kMmaTok * 64 * 4 <= kOpScratchBytes,
              "four-tile projection fold fits op scratch");
template <bool kRec>
__device__ __forceinline__ void qk_flush4(uint8_t *smem, uint8_t *arena, int h, int lc, int pair0, int pair1, int tid,
                                          int lane, int warp, const float (&run0)[4], const float (&run1)[4],
                                          uint32_t epoch) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  store_partial(fold, 64, warp, 2, lane, run0);
  store_partial(fold, 64, warp, 3, lane, run1);
  consumer_sync();
  for (int i = tid; i < kQ * 64; i += kConsumerThreads) {
    const int tok = i >> 6, row = i & 63;
    const int pair = row < 32 ? pair0 : pair1;
    const int rel = row & 31;
    const int tile = 16 * h + 2 * pair + (rel >> 4);
    const int slot = qk_pair_slot(h, lc, pair);
    const float v = fold_partials(fold, 64, tok, row);
    if constexpr (kRec) {
      qk_part_rec_store(arena, tile, slot, rel & 15, v, epoch);
    } else {
      float *dst = reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
      dst[tok * 16 + (rel & 15)] = v;
    }
  }
  if constexpr (!kRec)
    consumer_sync();
}

template <bool kRelaxed>

__device__ __forceinline__ int qk_arrive_last(uint8_t *smem, uint8_t *arena, int h, uint32_t epoch, int tid) {
  int *last = reinterpret_cast<int *>(smem + proj::kRedOff);
  if (tid == 0) {
    uint32_t old;
    uint32_t *word = Counter::at(arena, kCntHead + h).word;
    if constexpr (kRelaxed)
      asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(word) : "memory");
    else
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(word) : "memory");
    *last = old + 1u == qk_head_arrivals(h) * epoch ? h : -1;
  }
  consumer_sync();
  return *last;
}

// The head-arrival atom (it only elects the head's QKFIN CTA; QKFIN polls the epoch-tagged partials of every PROJ CTA of
// the head) is issued by the caller before the NORM (head_arrive), arr_pre is its result (tid 0).
__device__ __forceinline__ uint32_t head_arrive(uint8_t *arena, int cta) {
  uint32_t old;
  asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;"
               : "=r"(old)
               : "l"(Counter::at(arena, kCntHead + qk_head_of_cta(cta)).word)
               : "memory");
  return old;
}
template <bool kReplicatedXq>
__device__ __forceinline__ int op_proj(const MegaArgs &a, Consumer &cons, uint8_t *smem, uint8_t *arena,
                                       uint32_t xq_bar, uint32_t epoch, int cta, int tid, int lane, int warp,
                                       uint32_t arr_pre = 0u) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  const int nitems = end - begin;
  const int ks0 = begin % kProjPages;
  const int first = min(nitems, kProjPages - ks0);
  const int second = nitems - first;
  const uint32_t act_stride = kReplicatedXq ? proj::kActStride : uint32_t(nitems * kProjPageK + 16);

  if constexpr (!kReplicatedXq) {
    if (tid == 0) {
      asm volatile("fence.proxy.async.global;" ::: "memory");
      constexpr uint32_t kScaleBytesPerSlice = kQkGroups * kMmaTok;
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
  }
  const uint32_t act_s = smem_u32(smem + proj::kActOff);
  const uint32_t scl_s = smem_u32(smem + proj::kActScaleOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, kQkGroups);
  const int first_pair = begin / kProjPages;
  int cur_pair = first_pair;
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t arr_old = arr_pre;
#pragma unroll 1
  for (int item = begin; item < end; ++item) {
    const int pair = item / kProjPages;
    if (pair != cur_pair) {
      if constexpr (kReplicatedXq)
        qk_quartet_fold(run0, run1);
      float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
      store_partial(fold, 64, warp, 0, lane, run0);
      store_partial(fold, 64, warp, 1, lane, run1);
      run0[0] = run0[1] = run0[2] = run0[3] = 0.f;
      run1[0] = run1[1] = run1[2] = run1[3] = 0.f;
      cur_pair = pair;
    }
    const uint32_t slot_s = cons.acquire();
    if constexpr (kReplicatedXq) {
      qk_mx_quartet_step2(slot_s, slot_s + kQkPageBytes, kScaleOff, act_s, scl_s, (item % kProjPages) * kQkGroups, lane,
                          warp, run0, run1);
    } else {
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) {
        const int g = warp * 4 + g4;
        const int act_group = kReplicatedXq ? (item % kProjPages) * kQkGroups + g : (item - begin) * kQkGroups + g;
        qk_mx_step2<kReplicatedXq>(slot_s, slot_s + kQkPageBytes, kScaleOff, g, act_s, act_stride, scl_s, act_group,
                                   lane, run0, run1);
      }
    }
    cons.release(lane);
  }
  if constexpr (kReplicatedXq)
    qk_quartet_fold(run0, run1);
  if (cur_pair != first_pair) {
    qk_flush4<kReplicatedXq>(smem, arena, h, lc, first_pair, cur_pair, tid, lane, warp, run0, run1, epoch);
  } else {
    const int tile0 = 16 * h + 2 * cur_pair;
    const int slot = qk_pair_slot(h, lc, cur_pair);
    qk_flush2<kReplicatedXq>(smem, arena, tile0, slot, tile0 + 1, slot, tid, lane, warp, run0, run1, epoch);
  }
  if constexpr (kReplicatedXq) {
    int *last = reinterpret_cast<int *>(smem + proj::kRedOff);
    if (tid == 0)
      *last = arr_old + 1u == qk_head_arrivals(h) * epoch ? h : -1;
    consumer_sync();
    return *last;
  }
  return qk_arrive_last<kReplicatedXq>(smem, arena, h, epoch, tid);
}

constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kMmaTok * 16 * 4;
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4;
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");

__device__ __forceinline__ float qk_torch_mean(uint4 raw, int lane) {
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

  const float x = __fadd_rn(__fadd_rn(__fadd_rn(as[0], as[1]), as[2]), as[3]);
  const float y = __fadd_rn(__fadd_rn(__fadd_rn(bs[0], bs[1]), bs[2]), bs[3]);
  const float val = __fadd_rn(x, y);
  return torch_tree_mean<kD>(val, lane);
}

__device__ __forceinline__ void op_qkfin(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                         uint32_t epoch, int cta, int h, int tid, int lane,
                                         int warp, int64_t pre_pos = 0, int pre_past = 0) {
  const int H = a.heads;
  const bool is_k = (h == H);

  __nv_bfloat16 *gamma_s = reinterpret_cast<__nv_bfloat16 *>(smem + kQfGammaOff);


  if (warp < kQ) {
    const int tok = warp;
    const int ti = 16 * h + (lane >> 1);
    uint4 pre_g = make_uint4(0u, 0u, 0u, 0u);
    float pre_c[8], pre_s[8];
    {
      static_assert(kQ == 1, "production QKFIN operand registers: one token (tok == 0)");
      pre_g = reinterpret_cast<const uint4 *>(is_k ? a.k_gamma : a.q_gamma)[lane];
      if (lane < 8) {
        const float4 *rr = reinterpret_cast<const float4 *>(a.rope + pre_pos * kR + (lane & 3) * 8);
        const float4 c0 = rr[0], c1 = rr[1], s0 = rr[8], s1 = rr[9];
        pre_c[0] = c0.x;
        pre_c[1] = c0.y;
        pre_c[2] = c0.z;
        pre_c[3] = c0.w;
        pre_c[4] = c1.x;
        pre_c[5] = c1.y;
        pre_c[6] = c1.z;
        pre_c[7] = c1.w;
        pre_s[0] = s0.x;
        pre_s[1] = s0.y;
        pre_s[2] = s0.z;
        pre_s[3] = s0.w;
        pre_s[4] = s1.x;
        pre_s[5] = s1.y;
        pre_s[6] = s1.z;
        pre_s[7] = s1.w;
      }
    }
    uint4 raw;
    {
      float4 v0, v1;
      const int slots = qk_tile_slots(ti);
      {
        static_assert(kQ == 1, "projection partial records: one token");
        const uint8_t *rb = arena + qk_part_rec_off(h, 0, 0, lane);
        uint32_t pv[3][8];
        // Two 8-B records (each tagged, single-copy atomic) per v2.b64 access: rows 8 * (lane & 1) + 2q, + 1 of tile ti
        // (the warp's access is 512 contiguous bytes); a pass re-reads only stale pairs.
        uint32_t pend = 0u;
#pragma unroll
        for (int sl = 0; sl < 3; ++sl)
          if (sl < slots)
            pend |= 0xfu << (4 * sl);
        while (__any_sync(0xffffffffu, pend != 0u)) {
          const uint32_t want = pend;
          uint64_t r[3][4][2];
#pragma unroll
          for (int sl = 0; sl < 3; ++sl)
#pragma unroll
            for (int q = 0; q < 4; ++q)
              if ((want >> (4 * sl + q)) & 1u)
                asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
                             : "=l"(r[sl][q][0]), "=l"(r[sl][q][1])
                             : "l"(rb + size_t(sl * 4 + q) * 512)
                             : "memory");
#pragma unroll
          for (int sl = 0; sl < 3; ++sl)
#pragma unroll
            for (int q = 0; q < 4; ++q)
              if (((want >> (4 * sl + q)) & 1u) && uint32_t(r[sl][q][0] >> 32) == epoch &&
                  uint32_t(r[sl][q][1] >> 32) == epoch) {
                pv[sl][2 * q] = uint32_t(r[sl][q][0]);
                pv[sl][2 * q + 1] = uint32_t(r[sl][q][1]);
                pend &= ~(1u << (4 * sl + q));
              }
        }
        v0 = make_float4(__uint_as_float(pv[0][0]), __uint_as_float(pv[0][1]), __uint_as_float(pv[0][2]),
                         __uint_as_float(pv[0][3]));
        v1 = make_float4(__uint_as_float(pv[0][4]), __uint_as_float(pv[0][5]), __uint_as_float(pv[0][6]),
                         __uint_as_float(pv[0][7]));
#pragma unroll
        for (int sl = 1; sl < 3; ++sl) {
          if (sl < slots) {
            v0.x = __fadd_rn(v0.x, __uint_as_float(pv[sl][0]));
            v0.y = __fadd_rn(v0.y, __uint_as_float(pv[sl][1]));
            v0.z = __fadd_rn(v0.z, __uint_as_float(pv[sl][2]));
            v0.w = __fadd_rn(v0.w, __uint_as_float(pv[sl][3]));
            v1.x = __fadd_rn(v1.x, __uint_as_float(pv[sl][4]));
            v1.y = __fadd_rn(v1.y, __uint_as_float(pv[sl][5]));
            v1.z = __fadd_rn(v1.z, __uint_as_float(pv[sl][6]));
            v1.w = __fadd_rn(v1.w, __uint_as_float(pv[sl][7]));
          }
        }
      }
      raw.x = pack_bf16x2(v0.x, v0.y);
      raw.y = pack_bf16x2(v0.z, v0.w);
      raw.z = pack_bf16x2(v1.x, v1.y);
      raw.w = pack_bf16x2(v1.z, v1.w);
    }

    static_assert(torch_reduce_bw(kQ * 8, kD) == 64 && torch_reduce_bw(kQ * 9, kD) == 64 &&
                      torch_reduce_bw(kQ, kD) == 64,
                  "qk norm layouts (Q=1)");
    const float mean = qk_torch_mean(raw, lane);
    const float rs = gemma_rs_mean(mean, kRmsNormEps);
    float v[8], n[8];
    {
      const uint4 gg = pre_g;
      const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        n[2 * j] = gemma_apply(bf16_lo(rw[j]), rs, bf16_lo(gw[j]));
        n[2 * j + 1] = gemma_apply(bf16_hi(rw[j]), rs, bf16_hi(gw[j]));
      }
    }

    if (lane < 8) {
      const bool lo = lane < 4;
      const int partner = lo ? lane + 4 : lane - 4;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
        const int d = (lo ? lane : lane - 4) * 8 + i;
        const float c = pre_c[i], s = pre_s[i];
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

      uint8_t *row_c = a.cache + (size_t(pre_past) + tok) * kD + lane * 8;
      *reinterpret_cast<uint2 *>(row_c) = make_uint2(qlo, qhi);
      coll::st_rec_gpu(arena + kK8RecOff + size_t(lane) * 16, qlo, qhi, 0u, epoch);
    } else {
#pragma unroll
      for (int c = 0; c < kQ8RecCopies; ++c)
        coll::st_rec_gpu(arena + q8_rec_off(c) + (size_t(h) * 32 + size_t(lane)) * 16, qlo, qhi, 0u, epoch);
    }
  }
  consumer_sync();

  if (is_k && tid == 0)
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

struct SplitInfo {
  int tok, split, vis_blocks;
  int past;
  bool sparse;
};
__device__ __forceinline__ SplitInfo split_info(const MegaArgs &a, int cta) {
  SplitInfo s;

  s.tok = cta / kAttnProdCtas;
  s.split = cta & 15;
  s.past = past_of(a);
  s.vis_blocks = (s.past + s.tok) / kBlockTokens + 1;
  s.sparse = s.vis_blocks > kTopK;
  return s;
}

__device__ __forceinline__ void kv_full_arrive_release(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void kv_full_wait_acquire(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tKV_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n\t"
               "@P1 bra KV_DONE_%=;\n\tbra KV_WAIT_%=;\n\tKV_DONE_%=:\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}

constexpr int kKvPrefetchMaxBlocks = 16384;
constexpr uint32_t kKvPrefetchChunk = 65536u;
__device__ __forceinline__ void prefetch_sparse_history(const MegaArgs &a, const SplitInfo &si, int cta, int ptid) {
  const int C = si.vis_blocks;
  if (C <= kTopK || C > kKvPrefetchMaxBlocks || ptid >= 32)
    return;
  const uint64_t bytes = uint64_t(si.past) * kD;
  const int nchunks = int((bytes + kKvPrefetchChunk - 1) / kKvPrefetchChunk);
#pragma unroll 1
  for (int j = cta + kAttnProdCtas * ptid; j < nchunks; j += kAttnProdCtas * 32) {
    const uint64_t off = uint64_t(j) * kKvPrefetchChunk;
    const uint64_t rem = bytes - off;
    prefetch_l2_bulk(a.cache + off, uint32_t(rem < kKvPrefetchChunk ? rem : kKvPrefetchChunk));
  }
}

// Early-id layers (kIaIdsEarly): the split's 8 selected KV blocks are L2-prefetched at kernel start (value-free; a
// record of another epoch -- ids not yet published -- is skipped, never waited for).
__device__ __forceinline__ void kv_prefetch_selected(const MegaArgs &a, const uint8_t *arena, uint32_t epoch, int cta,
                                                     int ptid) {
  const SplitInfo si = split_info(a, cta);
  const int pg = si.split * kBlocksPerSplit + ptid;
  if (ptid >= kBlocksPerSplit || !si.sparse)
    return;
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
  int blk;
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
  }
  const int max_row = si.past + kQ - 1;
  const int row0 = min((blk < 0 ? 0 : blk) * kBlockTokens, max_row);
  const int rows = min(kBlockTokens, max_row - row0 + 1);
  if (rows > 0)
    prefetch_l2_bulk(a.cache + size_t(row0) * kD, uint32_t(rows) * kD);
}

// The id record a KV producer lane reads in produce_attn, loaded right after the QK page issue (epoch-independent
// address; tag checked at use, stale -> wait_rec): no round trip after the KV slot wait (end of PROJ).
struct KvIds {
  uint64_t lo, hi;
};
__device__ __forceinline__ KvIds kv_ids_issue(const MegaArgs &a, const uint8_t *arena, int cta, int ptid) {
  KvIds k{0ull, 0ull};
  const SplitInfo si = split_info(a, cta);
  const int lane = ptid & 31, pwarp = ptid >> 5;
  const bool ll2 = si.vis_blocks >= kLLSplitMinBlocks;
  if (si.sparse && (ll2 ? lane < 2 : lane == 0))
    ld_rec(arena + (ll2 ? arena::ll2_off(si.tok, si.split * kBlocksPerSplit + 2 * pwarp + lane)
                        : arena::ll4_off(si.tok, si.split * 2 + (pwarp >> 1))),
           k.lo, k.hi);
  return k;
}

__device__ __forceinline__ void produce_attn(const MegaArgs &a, Producer &prod, uint8_t *arena,
                                             uint32_t epoch, int cta, int32_t *ids_s,
                                             const KvIds &kvi) {
  const SplitInfo si = split_info(a, cta);
  const int ptid = prod.ptid, pwarp = ptid >> 5;

  {

    const uint32_t item = prod.item;
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
    const int P = si.past;
    const int max_row = P + kQ - 1;
    static_assert(kQ == 1, "history/current split: the only row written by this call is row P");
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
    const bool ll2 = si.sparse && si.vis_blocks >= kLLSplitMinBlocks;
    const int lane = ptid & 31;
    const int panel = 2 * pwarp + (lane >> 4);
    const int r = lane & (kBlockTokens - 1);
    const int pg = si.split * kBlocksPerSplit + panel;
    const bool local_known = !si.sparse || pg < fs_nb || pg >= fs_lo;
    const int local_id = !si.sparse ? (pg < si.vis_blocks ? pg : -1) : (pg < fs_nb ? pg : si.vis_blocks - (kTopK - pg));
    const int local_row0 = (local_id < 0 ? 0 : local_id) * kBlockTokens;
    const bool local_hist_panel = local_row0 + kBlockTokens - 1 < P;
    const int local_row = min(local_row0 + r, max_row);
    uint32_t rowp_bytes = 0u;
    if (ptid == 0) {
#pragma unroll 1
      for (int p = 0; p < kBlocksPerSplit; ++p) {
        const int g = si.split * kBlocksPerSplit + p;
        if (si.sparse && !(g < fs_nb || g >= fs_lo))
          continue;
        const int id = !si.sparse ? (g < si.vis_blocks ? g : -1) : (g < fs_nb ? g : si.vis_blocks - (kTopK - g));
        const int row0 = (id < 0 ? 0 : id) * kBlockTokens;
        if (row0 + kBlockTokens - 1 >= P)
          rowp_bytes += uint32_t(row0 + kBlockTokens - P) * uint32_t(kD);
      }
    }
    mbar_wait(prod.ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
    if (ptid == 0 && rowp_bytes < uint32_t(kBlocksPerSplit) * kBlockTokens * kD)
      mbar_expect_tx(full, uint32_t(kBlocksPerSplit) * kBlockTokens * kD - rowp_bytes);
    producer_sync();
    if (local_known) {
      if (local_hist_panel) {
        if (r == 0)
          bulk_g2s_hint(dst0 + uint32_t(panel) * kKvPanelStride, a.cache + size_t(local_row0) * kD, kBlockTokens * kD,
                        full, prod.policy);
      } else if (local_row < P) {
        bulk_g2s_hint(dst0 + uint32_t(panel) * kKvPanelStride + uint32_t(r) * kD, a.cache + size_t(local_row) * kD, kD,
                      full, prod.policy);
      }
    }
    if (local_known && r == 0)
      ids_s[panel] = local_id;
    if (si.sparse) {
      const auto copy_ll_panel = [&](int p, int blk) {
        const int row0 = (blk < 0 ? 0 : blk) * kBlockTokens;
        if (row0 + kBlockTokens - 1 <= max_row)
          bulk_g2s_hint(dst0 + uint32_t(p) * kKvPanelStride, a.cache + size_t(row0) * kD, kBlockTokens * kD, full,
                        prod.policy);
      };
      if (ll2) {

        if (lane < 2) {
          const int p = 2 * pwarp + lane;
          const int pgl = si.split * kBlocksPerSplit + p;
          if (!(pgl < fs_nb || pgl >= fs_lo)) {
            uint32_t w0 = uint32_t(kvi.lo), w1, w2;
            if (uint32_t(kvi.hi >> 32) != epoch)
              wait_rec(arena + arena::ll2_off(si.tok, pgl), epoch, w0, w1, w2);
            ids_s[p] = int(w0);
            copy_ll_panel(p, int(w0));
          }
        }
      } else if (lane == 0) {
        const int pair = pwarp;
        const int b = si.split * kBlocksPerSplit + 2 * pair;
        const bool f0 = b < fs_nb || b >= fs_lo;
        const bool f1 = b + 1 < fs_nb || b + 1 >= fs_lo;
        if (!f0 || !f1) {
          uint32_t w0 = uint32_t(kvi.lo), w1 = uint32_t(kvi.lo >> 32), w2;
          if (uint32_t(kvi.hi >> 32) != epoch)
            wait_rec(arena + arena::ll4_off(si.tok, si.split * 2 + (pair >> 1)), epoch, w0, w1, w2);
          const uint32_t packed = (pair & 1) ? w1 : w0;
          if (!f0) {
            ids_s[2 * pair] = int(packed & 0xffffu);
            copy_ll_panel(2 * pair, int(packed & 0xffffu));
          }
          if (!f1) {
            ids_s[2 * pair + 1] = int(packed >> 16);
            copy_ll_panel(2 * pair + 1, int(packed >> 16));
          }
        }
      }

      __syncwarp();
      if (!local_known) {
        const int blk = ids_s[panel];
        const int row0 = (blk < 0 ? 0 : blk) * kBlockTokens;
        if (row0 + kBlockTokens - 1 > max_row) {
          const int row = min(row0 + r, max_row);
          bulk_g2s_hint(dst0 + uint32_t(panel) * kKvPanelStride + uint32_t(r) * kD, a.cache + size_t(row) * kD, kD,
                        full, prod.policy);
        }
      }
    }
    // The current row P of a forced / dense panel comes from this layer's K8 record (QKFIN): wait for it only after
    // the id waits and KV copies of the warp's other panels are issued, so they overlap the QKFIN hop.
    __syncwarp();
    {
      const bool need_rowp = local_known && !local_hist_panel;
      if (__any_sync(0xffffffffu, need_rowp)) {
        const uint8_t *kr = arena + kK8RecOff + size_t(2 * r) * 16;
        // Re-read only stale K8 records (lanes without the row P panel start fresh).
        const uint64_t fresh = uint64_t(epoch) << 32;
        uint64_t lo0 = 0, hi0 = fresh, lo1 = 0, hi1 = fresh;
        if (need_rowp) {
          coll::ld_rec_gpu(kr, lo0, hi0);
          coll::ld_rec_gpu(kr + 16, lo1, hi1);
        }
#pragma unroll 1
        while (!__all_sync(0xffffffffu, uint32_t(hi0 >> 32) == epoch && uint32_t(hi1 >> 32) == epoch)) {
          if (uint32_t(hi0 >> 32) != epoch)
            coll::ld_rec_gpu(kr, lo0, hi0);
          if (uint32_t(hi1 >> 32) != epoch)
            coll::ld_rec_gpu(kr + 16, lo1, hi1);
        }
        if (need_rowp) {
          const uint4 v = make_uint4(uint32_t(lo0), uint32_t(lo0 >> 32), uint32_t(lo1), uint32_t(lo1 >> 32));
          const uint32_t pbase = dst0 + uint32_t(panel) * kKvPanelStride + uint32_t(r) * 16u;
#pragma unroll 1
          for (int rr = max(P - local_row0, 0); rr < kBlockTokens; ++rr)
            sts_128(pbase + uint32_t(rr) * kD, v);
        }
      }
    }

    __syncwarp();
    if (lane == 0)
      kv_full_arrive_release(full);
    prod.item += 1;
    return;
  }
}

__device__ __forceinline__ float attn_exp2(float x) {
  float y;
  asm volatile("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float attn_log2(float x) {
  float y;
  asm volatile("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float attn_rcp(float x) {
  float y;
  asm volatile("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
constexpr size_t kPartRecOff = arena::kAttnPart + 0x40000;
constexpr size_t kLseRecOff = kPartRecOff + size_t(kSplits) * 16 * 96 * 8;
static_assert(kQ == 1 && kLseRecOff + size_t(16) * kSplits * 8 <= arena::kAttnStats && kPartRecOff % 8 == 0,
              "slice records fit the attention slab above every other kAttnPart user");
__device__ __forceinline__ void st_rec64_gpu(uint8_t *p, uint32_t v, uint32_t epoch) {
  const uint64_t r = uint64_t(v) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(r) : "memory");
}
__device__ __forceinline__ uint64_t ld_rec64_gpu(const uint8_t *p) {
  uint64_t r;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void softmax_prod_head(const float *score, uint32_t p8_s, uint8_t *lse_rec, uint32_t epoch,
                                                  float *stat_s, const bool (&sv)[4], int h, int lane, float c,
                                                  bool publish_lse) {
  float s[4];
  float m = -INFINITY;
  const float *score_quad = score + uint32_t(lane) * kAScoreKeyStride + 4 * h;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s[i] = sv[i] ? score_quad[i] : -INFINITY;
    m = fmaxf(m, s[i]);
  }
  m = warp_max(m);

  const bool live_slice = m != -INFINITY;
  const float mc = __fmul_rn(m, c);
  float l = 0.f;
  float prob[4] = {0.f, 0.f, 0.f, 0.f};
  if (live_slice) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = attn_exp2(__fsub_rn(__fmul_rn(s[i], c), mc));
      l += p;
      prob[i] = p;
    }
  }
  const uint32_t bytes = e4m3x2_from_f32(prob[0], prob[1]) | (e4m3x2_from_f32(prob[2], prob[3]) << 16);
  l = warp_sum(l);
  const uint32_t pdst = p8_s + uint32_t(h & 7) * kAP8PairStride + uint32_t(lane >> 3) * 64u + uint32_t(lane & 3) * 16u +
                        uint32_t(lane & 4) * 2u + uint32_t((h >> 3) ^ (lane >> 4)) * 4u;
  sts_u32(pdst, bytes);
  if (lane == 0) {
    const bool live = l >= 0.5f;

    const float lse = live ? __fadd_rn(mc, attn_log2(l)) : -INFINITY;

    if (publish_lse)
      st_rec64_gpu(lse_rec, __float_as_uint(lse), epoch);
    stat_s[h] = live ? attn_rcp(l) : 0.f;
  }
}

__device__ __forceinline__ void produce_softmax_head8(const MegaArgs &a, uint8_t *smem, uint8_t *arena, uint32_t epoch,
                                                      int cta, const int32_t *ids_s, int lane) {
  const SplitInfo si = split_info(a, cta);
  const float *score = reinterpret_cast<const float *>(smem + kAScoreOff);
  const uint32_t p8_s = smem_u32(smem + kAP8Off);
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  uint8_t *lse_rec = arena + kLseRecOff + (size_t(8) * kSplits + si.split) * 8;
  const int qpos = si.past + si.tok;
  const float c = __uint_as_float(kAttnLog2ScaleBits);

  named_sync(10, 9 * 32);
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = ids_s[slot & 7];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_head(score, p8_s, lse_rec, epoch, stat_s, sv, 8, lane, c, cta < kAttnCtas);

  named_sync(12, 9 * 32);
}

__device__ __forceinline__ void pv8_stage_values(uint32_t kv_s, int value_third, int global_warp, int lane,
                                                 uint2 (&vfrag)[4]) {
  const int tile = value_third * 8 + global_warp;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t vrow = kv_s + uint32_t(lane & 7) * kKvPanelStride + uint32_t(4 * ks + (lane >> 3)) * kD + kR;
    const uint32_t panel = vrow + uint32_t(tile & ~1) * 8u;
    const uint4 b = ldsm_32x16_trans_b8(panel);
    vfrag[ks] = (tile & 1) ? make_uint2(b.y, b.w) : make_uint2(b.x, b.z);
  }
}

__device__ __forceinline__ void pv8_compute_store(int H, const uint2 (&vfrag)[4], uint32_t p8_s, const float *stat_s,
                                                  uint8_t *prec, uint32_t epoch, int value_third, int global_warp,
                                                  int lane) {
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  uint4 pfrag[4];

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int g8 = lane >> 2, tig = lane & 3;
    const uint32_t pp = p8_s + uint32_t(g8) * kAP8PairStride + uint32_t(ks) * 64u + uint32_t(tig) * 16u;
    const uint4 raw = lds_128(pp);

    pfrag[ks] = ks < 2 ? raw : make_uint4(raw.y, raw.x, raw.w, raw.z);
  }
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    qmma(o, pfrag[ks], vfrag[ks].x, vfrag[ks].y);
  }
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  const float inv_lo = stat_s[g8], inv_hi = stat_s[g8 + 8];
  const int dp = (value_third * 64 + global_warp * 8 + t2) >> 1;
  if (g8 < H)
    st_rec64_gpu(prec + (size_t(g8) * 96 + dp) * 8, pack_bf16x2(__fmul_rn(o[0], inv_lo), __fmul_rn(o[1], inv_lo)),
                 epoch);
  if (g8 + 8 < H)
    st_rec64_gpu(prec + (size_t(g8 + 8) * 96 + dp) * 8, pack_bf16x2(__fmul_rn(o[2], inv_hi), __fmul_rn(o[3], inv_hi)),
                 epoch);
}

__device__ __forceinline__ void op_attn(const MegaArgs &a, Consumer &cons, uint8_t *smem, uint8_t *arena,
                                        uint32_t epoch, int cta, int tid, int lane, int warp, const int32_t *ids_s) {
  const int H = a.heads;
  const SplitInfo si = split_info(a, cta);
  float *score = reinterpret_cast<float *>(smem + kAScoreOff);
  uint8_t *p8 = smem + kAP8Off;
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);

  uint16_t *gpart =
      reinterpret_cast<uint16_t *>(arena + arena::kAttnPart) + (size_t(si.tok) * kSplits + si.split) * 16 * 192;
  float *gstat_tok = reinterpret_cast<float *>(arena + arena::kAttnStats) + size_t(si.tok) * 16 * kSplits * 2;
  const uint32_t q8_s = smem_u32(smem + kAQ8Off);
  const uint32_t p8_s = smem_u32(p8);

  {
    if (si.sparse && warp == 0 && !(a.ia_flags & kIaIdsEarly))
      prefetch_sparse_history(a, si, cta, lane);
  }
  {
    static_assert(kQ == 1 && kConsumerWarps == 8, "two Q8 records per consumer lane");
    const bool has1 = warp + 8 < H;
    const uint8_t *q8 = arena + q8_rec_off(cta / kAttnCtas);
    const uint8_t *rec0 = q8 + (size_t(warp) * 32 + size_t(lane)) * 16;
    const uint8_t *rec1 = q8 + (size_t(warp + 8) * 32 + size_t(lane)) * 16;
    uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    coll::ld_rec_gpu(rec0, lo0, hi0);
    if (has1)
      coll::ld_rec_gpu(rec1, lo1, hi1);
#pragma unroll 1
    while (!__all_sync(0xffffffffu, uint32_t(hi0 >> 32) == epoch && (!has1 || uint32_t(hi1 >> 32) == epoch))) {
      // Re-read only the stale record(s).
      if (uint32_t(hi0 >> 32) != epoch)
        coll::ld_rec_gpu(rec0, lo0, hi0);
      if (has1 && uint32_t(hi1 >> 32) != epoch)
        coll::ld_rec_gpu(rec1, lo1, hi1);
    }
    uint8_t *qs = smem + kAQ8Off + (lane >> 2) * kFragBytes;
    const int k0 = (lane & 3) * 8;

    const uint32_t a0 = frag_byte(warp, k0);
    const uint2 w_lo = make_uint2(uint32_t(lo0), has1 ? uint32_t(lo1) : 0u);
    const uint2 w_hi = make_uint2(uint32_t(lo0 >> 32), has1 ? uint32_t(lo1 >> 32) : 0u);
    const bool odd = ((lane >> 2) & 1) != 0;
    *reinterpret_cast<uint2 *>(qs + a0 + (odd ? 16u : 0u)) = odd ? w_hi : w_lo;
    *reinterpret_cast<uint2 *>(qs + a0 + (odd ? 0u : 16u)) = odd ? w_lo : w_hi;
  }

  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kConsumerThreads) : "memory");

  const uint32_t item0 = cons.item;

  uint4 aq[kD / 32];
  {
#pragma unroll
    for (int g = 0; g < kD / 32; ++g)
      aq[g] = lds_128(q8_s + g * kFragBytes + lane * 16);
  }
  uint32_t kv_s;
  {
    const uint32_t slot = cons.item & (kRingSlots - 1);
    kv_full_wait_acquire(cons.ring.full_s + slot * 8u, (cons.item >> 2) & 1u);
    kv_s = cons.ring.ring_s + slot * kRingSlotBytes;
  }
  cons.skip_release();
  const uint32_t krow0 = kv_s + uint32_t(lane >> 2) * kKvPanelStride + uint32_t(2 * warp) * kD + uint32_t(lane & 3) * 4;

  uint4 bk[kD / 32];
  {

    const uint32_t kmat_row = kv_s + uint32_t(lane & 7) * kKvPanelStride + uint32_t(2 * warp + (lane >> 4)) * kD +
                              uint32_t((lane >> 3) & 1) * 16u;
#pragma unroll
    for (int g = 0; g < kD / 32; ++g) {
      const uint32_t addr = kmat_row + uint32_t(g) * 32u;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bk[g].x), "=r"(bk[g].y), "=r"(bk[g].z), "=r"(bk[g].w)
                   : "r"(addr));
    }
  }
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int g = 0; g < kD / 32; ++g) {
    uint4 af;
    af = aq[g];
    {
      qmma(acc[0], af, bk[g].x, bk[g].y);
      qmma(acc[1], af, bk[g].z, bk[g].w);
    }
  }
  {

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
  }
  {
    if (H == 9)
      named_sync(10, 9 * 32);
    else
      consumer_sync();
  }

  uint2 pv_vfrag[4];
  pv8_stage_values(kv_s, cta / kAttnCtas, warp, lane, pv_vfrag);

  const float c = __uint_as_float(kAttnLog2ScaleBits);
  const int qpos = (si.past) + si.tok;

  bool sv[4];
  {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int slot = lane * 4 + i;
      const int blk = ids_s[slot & 7];
      sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
    }
  }
  {

    softmax_prod_head(score, p8_s, arena + kLseRecOff + (size_t(warp) * kSplits + si.split) * 8, epoch, stat_s, sv,
                      warp, lane, c, cta < kAttnCtas);
  }

  {

    if (H == 9)
      named_sync(12, 9 * 32);
    else
      named_sync(12, kConsumerThreads);
    pv8_compute_store(H, pv_vfrag, p8_s, stat_s, arena + kPartRecOff + size_t(si.split) * 16 * 96 * 8, epoch,
                      cta / kAttnCtas, warp, lane);
    named_sync(13, kConsumerThreads);

    const uint32_t slot0 = item0 & (kRingSlots - 1);
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(cons.ring.empty_s + slot0 * 8, 32);

    return;
  }
}

constexpr size_t kORecOff = arena::kOPayload;
constexpr int kORecCopies = 8;
constexpr size_t kORecCopyStride = 4096;
static_assert(54 * 4 * 16 <= kORecCopyStride &&
                  size_t(kORecCopies - 1) * kORecCopyStride + 54 * 4 * 16 <= arena::kXqAttn - arena::kOPayload &&
                  kORecOff % 16 == 0,
              "operand record copies fit the production payload slab, 16 B aligned");

__device__ __forceinline__ void op_combine(const MegaArgs &a, uint8_t *smem, uint8_t *arena, uint32_t epoch, int cta,
                                           int tid, int lane, int warp) {
  const int H = a.heads;
  constexpr int kOutWarps = 3;
  constexpr int kWeightWarp = kOutWarps;
  constexpr int kActiveWarps = kOutWarps;
  const int ctas_per_tok = 2 * H;
  const int t = cta / ctas_per_tok;
  const int local = cta - t * ctas_per_tok;
  const int h = (local % H);
  const int half = (local / H);
  {

    if (warp >= kActiveWarps)
      return;
  }
  float *w_s = reinterpret_cast<float *>(smem);

  const float *gstat = reinterpret_cast<const float *>(arena + arena::kAttnStats) + (size_t(t) * 16 + h) * kSplits * 2;

  float part[kSplits];
  uint32_t pair_part[kSplits / 2];
  float lse_lane = -INFINITY;
  float weight_lane = 0.f;
  if (warp < kOutWarps) {
    const int d = ((half * kOutWarps) + warp) * 32 + (2 * (lane & 15));
    const uint16_t *gpart =
        reinterpret_cast<const uint16_t *>(arena + arena::kAttnPart) + (size_t(t) * kSplits) * 16 * 192 + h * 192 + d;
    {
      const int slice_base = (lane >> 4) * (kSplits / 2);
      const uint8_t *prec = arena + kPartRecOff + (size_t(h) * 96 + size_t(d >> 1)) * 8;
      const uint8_t *lrec = arena + kLseRecOff + (size_t(h) * kSplits + size_t(lane & 15)) * 8;
      uint64_t rp[kSplits / 2], rl;
#pragma unroll
      for (int s = 0; s < kSplits / 2; ++s)
        rp[s] = ld_rec64_gpu(prec + size_t(slice_base + s) * 16 * 96 * 8);
      rl = ld_rec64_gpu(lrec);
      for (;;) {
        bool ok = uint32_t(rl >> 32) == epoch;
#pragma unroll
        for (int s = 0; s < kSplits / 2; ++s)
          ok = ok && uint32_t(rp[s] >> 32) == epoch;
        if (__all_sync(0xffffffffu, ok))
          break;
        if (uint32_t(rl >> 32) != epoch)
          rl = ld_rec64_gpu(lrec);
#pragma unroll
        for (int s = 0; s < kSplits / 2; ++s)
          if (uint32_t(rp[s] >> 32) != epoch)
            rp[s] = ld_rec64_gpu(prec + size_t(slice_base + s) * 16 * 96 * 8);
      }
      lse_lane = lane < kSplits ? __uint_as_float(uint32_t(rl)) : -INFINITY;
      {
        const float lse = lse_lane;
        const float M = warp_max(lse);
        float w = 0.f;
        if (lane < kSplits && lse != -INFINITY)
          w = attn_exp2(__fsub_rn(lse, M));
        const float W = warp_sum(w);
        const float invW = W > 0.f ? attn_rcp(W) : 0.f;
        weight_lane = __fmul_rn(w, invW);
      }
#pragma unroll
      for (int s = 0; s < kSplits / 2; ++s)
        pair_part[s] = uint32_t(rp[s]);
    }
  }

  if (warp < kOutWarps) {
    const int group_in_head = (half * kOutWarps) + warp;
    const int out_lane = 2 * (lane & 15) + (lane >> 4);
    const int d = group_in_head * 32 + out_lane;
    float acc = 0.f;
    {
      float acc_lo = 0.f, acc_hi = 0.f;
      const int slice_base = (lane >> 4) * (kSplits / 2);
#pragma unroll
      for (int s = 0; s < kSplits / 2; ++s) {
        const float w = __shfl_sync(0xffffffffu, weight_lane, slice_base + s);
        const float2 next = attn_pair_fma(w, w, bf16_lo(pair_part[s]), bf16_hi(pair_part[s]), acc_lo, acc_hi);
        acc_lo = next.x;
        acc_hi = next.y;
      }

      acc_lo = __fadd_rn(acc_lo, __shfl_xor_sync(0xffffffffu, acc_lo, 16));
      acc_hi = __fadd_rn(acc_hi, __shfl_xor_sync(0xffffffffu, acc_hi, 16));
      acc = lane < 16 ? acc_lo : acc_hi;
    }
    const float v = round_bf16(acc);
    const float amax = warp_max(fabsf(v));
    int e;
    e = mx_exponent_bf16_value(amax);
    const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
    {
      static_assert(kQ == 1, "operand records carry the single token row");

      const int g = h * 6 + group_in_head;
      const uint32_t scale_bits = __float_as_uint(ue8m0_to_f32(uint8_t(mx_scale_byte(e))));
      const int q = lane & 3;
      uint32_t w_lo = 0u, w_hi = 0u;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = 2 * q + (s >> 1) + 16 * (s & 1);
        w_lo |= (__shfl_sync(0xffffffffu, pb, src) & 0xffu) << (8 * s);
        w_hi |= (__shfl_sync(0xffffffffu, pb, src + 8) & 0xffu) << (8 * s);
      }
      if (lane < 4 * kORecCopies)
        coll::st_rec_gpu(arena + kORecOff + size_t(lane >> 2) * kORecCopyStride + (size_t(g) * 4 + size_t(q)) * 16,
                         w_lo, w_hi, scale_bits, epoch);
    }
  }
}

constexpr int kOprojFourPageBase = kOprojCtas - 4;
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

__device__ __forceinline__ void store_oproj_q1(float *fold, int warp, int tile, int lane, const float (&run)[4]) {
  if ((lane & 3) == 0) {
    const int g8 = lane >> 2;
    float *w = fold + size_t(warp) * kOprojFoldPitch + tile * 16;
    w[g8] = run[0];
    w[g8 + 8] = run[2];
  }
}

__device__ __forceinline__ uint64_t oproj_add_f32x2(uint64_t acc, uint2 value) {
  uint64_t result;
  asm volatile("{ .reg .b64 pair;\n\t"
               "mov.b64 pair, {%2, %3};\n\t"
               "add.rn.f32x2 %0, %1, pair; }"
               : "=l"(result)
               : "l"(acc), "r"(value.x), "r"(value.y));
  return result;
}

__device__ __forceinline__ void produce_oproj_pages(const MegaArgs &a, Producer &prod, int cta) {
  const uint32_t pb = oproj_page_bytes(a.heads);
#pragma unroll 1
  for (int item = 0; item < oproj_items(cta); ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}

constexpr int kOprojPrefixItems = 3;
__device__ __forceinline__ void produce_oproj_prefix(const MegaArgs &a, Producer &prod, int cta) {
  const uint32_t pb = oproj_page_bytes(a.heads);
#pragma unroll 1
  for (int item = 0; item < kOprojPrefixItems; ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * pb, pb);
  }
}
__device__ __forceinline__ void op_oproj(const MegaArgs &a, Consumer &cons, uint8_t *smem, uint8_t *arena,
                                         uint32_t epoch, int cta, int tid, int lane, int warp) {
  const int H = a.heads;
  const int K = oproj_k(H), G = oproj_groups(H);
  uint32_t rcpt_early = 0u;
  {
    if (tid < 32 * coll::kPushWarps)
      rcpt_early = coll::exch_receipt_poll(arena);
  }

  const int g0 = H == 9 ? (warp < 6 ? warp * 7 : 42 + (warp - 6) * 6) : warp * 6;
  const bool has_seventh = H == 9 && warp < 6;
  const uint8_t *orec = arena + kORecOff + size_t(cta % kORecCopies) * kORecCopyStride + size_t(lane & 3) * 16u;
  uint64_t rlo[7], rhi[7];
  {
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if (i < 6 || has_seventh)
        coll::ld_rec_gpu(orec + size_t(g0 + i) * 64u, rlo[i], rhi[i]);
  }
  const uint32_t scale_off = page_scale_off(1, G);
  int nitems = oproj_items(cta);

  const bool split = cta < (kAttnProdCtas);
  Consumer wo{cons.ring, split ? cons.item - uint32_t(kOprojPrefixItems + 1) : cons.item};

  constexpr int kSnapshotItems = 3;
  uint4 wo_pre_a[kSnapshotItems][7];
  float wo_pre_sa_lo[kSnapshotItems][7];
  float wo_pre_sa_hi[kSnapshotItems][7];

  const bool tail1 = nitems < kSnapshotItems;
  {
    if (tail1) {
      const uint32_t page_s = wo.acquire();
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int g = g0 + i;
        wo_pre_a[0][i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
        const uint32_t sw = lds_u16(page_s + scale_off + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
        wo_pre_sa_lo[0][i] = ue8m0_to_f32(sw & 0xffu);
        wo_pre_sa_hi[0][i] = ue8m0_to_f32(sw >> 8);
      }
      if (has_seventh) {
        const int g = g0 + 6;
        wo_pre_a[0][6] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
        const uint32_t sw = lds_u16(page_s + scale_off + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
        wo_pre_sa_lo[0][6] = ue8m0_to_f32(sw & 0xffu);
        wo_pre_sa_hi[0][6] = ue8m0_to_f32(sw >> 8);
      }
      wo.skip_release();
    } else {
#pragma unroll
      for (int item = 0; item < kSnapshotItems; ++item) {
        const uint32_t page_s = wo.acquire();
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          const int g = g0 + i;
          wo_pre_a[item][i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
          const uint32_t sw = lds_u16(page_s + scale_off + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
          wo_pre_sa_lo[item][i] = ue8m0_to_f32(sw & 0xffu);
          wo_pre_sa_hi[item][i] = ue8m0_to_f32(sw >> 8);
        }
        if (has_seventh) {
          const int g = g0 + 6;
          wo_pre_a[item][6] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
          const uint32_t sw = lds_u16(page_s + scale_off + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
          wo_pre_sa_lo[item][6] = ue8m0_to_f32(sw & 0xffu);
          wo_pre_sa_hi[item][6] = ue8m0_to_f32(sw >> 8);
        }
        if (item == 0 && split && nitems > kOprojPrefixItems)
          wo.release(lane);
        else
          wo.skip_release();
      }
    }
  }

  uint32_t b0[7], b1[7];
  float sb_lo[7], sb_hi[7];

  {
    bool ready = true;
#pragma unroll
    for (int i = 0; i < 7; ++i)
      if (i < 6 || has_seventh)
        ready = ready && uint32_t(rhi[i] >> 32) == epoch;
    ready = __all_sync(0xffffffffu, ready);
    while (!ready) {
      // Re-read only the stale records (each 16-B record carries its own tag).
#pragma unroll
      for (int i = 0; i < 7; ++i)
        if ((i < 6 || has_seventh) && uint32_t(rhi[i] >> 32) != epoch)
          coll::ld_rec_gpu(orec + size_t(g0 + i) * 64u, rlo[i], rhi[i]);
      ready = true;
#pragma unroll
      for (int i = 0; i < 7; ++i)
        if (i < 6 || has_seventh)
          ready = ready && uint32_t(rhi[i] >> 32) == epoch;
      ready = __all_sync(0xffffffffu, ready);
    }
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      if (i < 6 || has_seventh) {
        b0[i] = uint32_t(rlo[i]);
        b1[i] = uint32_t(rlo[i] >> 32);
        sb_lo[i] = __uint_as_float(uint32_t(rhi[i]));
        sb_hi[i] = sb_lo[i];
      }
    }
  }
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);

  constexpr int kFoldPitch = kOprojFoldPitch;

  {
    if (tail1) {

      float run0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float sa0_lo = wo_pre_sa_lo[0][i], sa0_hi = wo_pre_sa_hi[0][i];
        float d0[4];
        qmma_zero(d0, wo_pre_a[0][i], b0[i], b1[i]);
        oproj_pair_mxfma(run0, d0, sa0_lo, sa0_hi, sb_lo[i]);
      }
      if (has_seventh) {
        const float sa0_lo = wo_pre_sa_lo[0][6], sa0_hi = wo_pre_sa_hi[0][6];
        float d0[4];
        qmma_zero(d0, wo_pre_a[0][6], b0[6], b1[6]);
        oproj_pair_mxfma(run0, d0, sa0_lo, sa0_hi, sb_lo[6]);
      }
      store_oproj_q1(fold, warp, 0, lane, run0);
    } else {

      float run0[4] = {0.f, 0.f, 0.f, 0.f};
      float run1[4] = {0.f, 0.f, 0.f, 0.f};
      float run2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float sa0_lo = wo_pre_sa_lo[0][i], sa0_hi = wo_pre_sa_hi[0][i];
        const float sa1_lo = wo_pre_sa_lo[1][i], sa1_hi = wo_pre_sa_hi[1][i];
        const float sa2_lo = wo_pre_sa_lo[2][i], sa2_hi = wo_pre_sa_hi[2][i];
        float d0[4], d1[4], d2[4];
        qmma_zero(d0, wo_pre_a[0][i], b0[i], b1[i]);
        qmma_zero(d1, wo_pre_a[1][i], b0[i], b1[i]);
        qmma_zero(d2, wo_pre_a[2][i], b0[i], b1[i]);
        oproj_pair_mxfma(run0, d0, sa0_lo, sa0_hi, sb_lo[i]);
        oproj_pair_mxfma(run1, d1, sa1_lo, sa1_hi, sb_lo[i]);
        oproj_pair_mxfma(run2, d2, sa2_lo, sa2_hi, sb_lo[i]);
      }
      if (has_seventh) {
        const float sa0_lo = wo_pre_sa_lo[0][6], sa0_hi = wo_pre_sa_hi[0][6];
        const float sa1_lo = wo_pre_sa_lo[1][6], sa1_hi = wo_pre_sa_hi[1][6];
        const float sa2_lo = wo_pre_sa_lo[2][6], sa2_hi = wo_pre_sa_hi[2][6];
        float d0[4], d1[4], d2[4];
        qmma_zero(d0, wo_pre_a[0][6], b0[6], b1[6]);
        qmma_zero(d1, wo_pre_a[1][6], b0[6], b1[6]);
        qmma_zero(d2, wo_pre_a[2][6], b0[6], b1[6]);
        oproj_pair_mxfma(run0, d0, sa0_lo, sa0_hi, sb_lo[6]);
        oproj_pair_mxfma(run1, d1, sa1_lo, sa1_hi, sb_lo[6]);
        oproj_pair_mxfma(run2, d2, sa2_lo, sa2_hi, sb_lo[6]);
      }
      store_oproj_q1(fold, warp, 0, lane, run0);
      store_oproj_q1(fold, warp, 1, lane, run1);
      store_oproj_q1(fold, warp, 2, lane, run2);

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
          wt_scale_pair(page_s, scale_off, g, lane, sa_lo, sa_hi);
          float d[4];
          qmma_zero(d, aw, b0[i], b1[i]);
          oproj_pair_mxfma(next, d, sa_lo, sa_hi, sb_lo[i]);
        }
        if (has_seventh) {
          const int g = g0 + 6;
          const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
          float sa_lo, sa_hi;
          wt_scale_pair(page_s, scale_off, g, lane, sa_lo, sa_hi);
          float d[4];
          qmma_zero(d, aw, b0[6], b1[6]);
          oproj_pair_mxfma(next, d, sa_lo, sa_hi, sb_lo[6]);
        }
        wo.skip_release();
        store_oproj_q1(fold, warp, item, lane, next);
      }
    }
  }

  if (warp < coll::kPushWarps) {
    asm volatile("bar.sync 11, %0;" ::"n"(kConsumerThreads) : "memory");
  } else {
    asm volatile("barrier.cta.arrive 11, %0;" ::"n"(kConsumerThreads) : "memory");
  }

  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  int chunk = -1, t = 0, rec = 0, r = 0, row_end = 0;

  const int ptid = (warp < coll::kPushWarps ? lane : kConsumerThreads);
  if (cta < kOprojCtas) {
    int nrec = kMainRecords;

    if (ptid < kQ * nrec) {
      t = ptid / nrec;
      rec = ptid - t * nrec;
      r = kAttnRsRecElems * rec;
      chunk = cta;
      row_end = nitems * 16;
    }
  } else if (ptid < nitems * kQ * kHelperRecords) {
    const int item = ptid / (kQ * kHelperRecords);
    const int rem = ptid - item * (kQ * kHelperRecords);
    t = rem / kHelperRecords;
    const int rec_local = rem - t * kHelperRecords;
    rec = kMainRecords + rec_local;
    r = item * 16 + kAttnRsRecElems * rec_local;
    chunk = oproj_chunk(cta, item);
    row_end = item * 16 + 16;
  }

  static_assert(kQ * kMainRecords <= 32 && 3 * kQ * kHelperRecords <= 32 && coll::kPushWarps * 4 == kWorld &&
                    coll::kPushWarps <= kConsumerWarps,
                "every production OPROJ pusher is a lane of warps 0..3 (early receipt load)");
  if (chunk >= 0) {
    const uint32_t rcpt = rcpt_early;
    float sum[kAttnRsRecElems] = {};
    uint32_t fw_s = smem_u32(fold + size_t(t) * kFoldPitch + r);
    constexpr uint32_t kFoldWarpStride = 1 * kFoldPitch * sizeof(float);
    {
      static_assert(kAttnRsRecElems == 6, "three FP32 pairs per wire record");
      uint64_t sum01 = 0, sum23 = 0, sum45 = 0;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {

        sum01 = oproj_add_f32x2(sum01, lds_64(fw_s));
        sum23 = oproj_add_f32x2(sum23, lds_64(fw_s + 8u));
        if (r + 4 < row_end)
          sum45 = oproj_add_f32x2(sum45, lds_64(fw_s + 16u));
        fw_s += kFoldWarpStride;
      }
      sum[0] = __uint_as_float(uint32_t(sum01));
      sum[1] = __uint_as_float(uint32_t(sum01 >> 32));
      sum[2] = __uint_as_float(uint32_t(sum23));
      sum[3] = __uint_as_float(uint32_t(sum23 >> 32));
      sum[4] = __uint_as_float(uint32_t(sum45));
      sum[5] = __uint_as_float(uint32_t(sum45 >> 32));
    }
    coll::exch_receipt_check(arena, epoch, rcpt);
    coll::exch_push_record_quarter(a.peers, a.rank, chunk, t, rec, epoch, sum, warp);
  }
}

} // namespace attn
} // namespace m3ia
