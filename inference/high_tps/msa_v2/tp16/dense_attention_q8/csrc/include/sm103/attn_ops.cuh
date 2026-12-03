// Dense attention persistent mega-kernel (every rank): OP bodies.
// CTA roles (152 CTAs x 384 threads, 8 consumer + 4 producer warps):
//   NORM   CTAs 72..135 (8 tok x 8 slices)      z, residual_out, Norm, xq -> arena kXqAttn (+ public xq)
//   PROJ   CTAs 0..147 (160 tiles x 7 K-pages)  Q (128 tiles) + K (16) + V (16) MXFP8 tiles, FP32 tile partials
//   QKFIN  last-arrival PROJ CTA per head-slot   Q: norm + RoPE + Q8 -> kQ8; K: norm + RoPE + K8 -> k_cache[P..P+7];
//                                                        V: E4M3(Vp) -> v_cache[P..P+7]
//   ATTN   CTAs 0..147 (kSplits whole-chunk key ranges)   all 64 (tok, head) rows x one contiguous key range,
//                                                streamed as 64-key ring items (8 K + 8 V panels). Two bodies, selected
//                                                by the host from past (ceil((past + 8) / 64) > kSplits * kRingSlots):
//                                                op_attn_warp (attn_warp.cuh; mma.sync, one consumer warp per token)
//                                                and op_attn (tcgen05; two items = one 128-key tile, producer-packed
//                                                canonical K, M64N128 QK + four M64N256K32 PV in TMEM). Both: online
//                                                softmax with the running maximum, P8 = E4M3(p), FP32 (O_s, m_s, l_s)
//   COMBINE CTAs 0..63 (one per (tok, head))    merge (flash-decoding over the kSplits partials) + Oq = Qmx(B(out))
//                                                -> kOPayload / kOScales
//   OPROJ  consumers 0..147 + producer tails 148..151   448 tiles of 16 rows x 2048 K, FP32 fold, BF16 records
//   OWNER  producer warps of CTAs 0..111 (8 tok x 14 groups)   reduce-scatter sum over 16 sources -> attn_out slice
//   GATHER quarters 112..119 / 120..127 / 136..143 / 144..151   all-gather of the 15 remote slices
// The PROJ / QKFIN / OPROJ / record machinery is that of the indexer-attention kernels; ATTN and COMBINE are the
// dense split / merge.
#pragma once
#include "m3_ring.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_proj.cuh"
#include "m3_collective.cuh"

namespace m3 {
namespace attn {

#include "attn_tcpv.cuh"

// ---------------------------------------------------------------------------------------------------
// CTA sets
// ---------------------------------------------------------------------------------------------------
constexpr int kNormBase = kQ * kHeadsPerRank + 8;          // 72: 64 sliced NORM CTAs 72..135 (all are PROJ CTAs)
static_assert(kNormBase + kQ * proj::kNormSlices <= kProjCtas, "NORM CTAs are PROJ CTAs");
constexpr int kCombineCtas = kQ * kHeadsPerRank;           // 64: COMBINE CTA c = (tok c >> 3, head c & 7) = attention row c
constexpr int kGatherBase = 120;
constexpr int kGather2Base = 144;
constexpr int kGather3Base = 112;
constexpr int kGather4Base = 136;
static_assert(kGatherBase + kQ <= kGather4Base && kGather4Base + kQ <= kGather2Base &&
              kGather2Base + kQ <= kGrid && kGather3Base + kQ <= kGatherBase,
              "four disjoint gather cohorts fit the 152-CTA grid");

// ---------------------------------------------------------------------------------------------------
// PROJ over 148 CTAs, page p = tile * 7 + kslice (160 tiles: head-slot h owns tiles 16h..16h+15; h = 8 is the K
// head, h = 9 the V head). Head-slots 0..3 use 16 CTAs each (3 or 4 pair-items per CTA), slots 4..9 use 14 CTAs with
// 4 pair-items each. Every CTA publishes FP32 tile partials to arena kQkPart [tile][slot][tok][16] (slot 0 = the
// contributor owning the tile's kslice 0; each tile has 2 or 3 contributors) and adds one arrival on kCntHead + h.
// ---------------------------------------------------------------------------------------------------
constexpr int kQkGroups = kProjPageK / 32;   // 32 K-groups per page
__device__ __forceinline__ int qk_head_of_cta(int cta) { return cta < 64 ? (cta >> 4) : 4 + (cta - 64) / 14; }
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
// Equal-K pages from adjacent tiles are one ring item. Head-slots 0..3 split every seven-item tile pair
// across two CTAs; slots 4..9 use four items per CTA, so a pair has two or three contributors.
__device__ __forceinline__ int qk_tile_slots(int t) {
  const int h = t >> 4;
  if (h < 4) return 2;
  const int pair = (t & 15) >> 1;
  return (7 * pair + 6) / 4 - (7 * pair) / 4 + 1;
}
__device__ __forceinline__ uint32_t qk_head_arrivals(int h) { return h < 4 ? 16u : 14u; }

// Two non-contiguous 16-row pages with the same K slice fill one 0x8400 ring slot.
__device__ __forceinline__ void produce_qk_pages(Producer& prod, const uint8_t* qk_pages, int cta) {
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

// One equal-K pair step: load the activation fragment and its scale once, then apply it to two
// independent 16-row weight tiles. Per-group zero-C QMMA, then fmaf(d, sa * sb, run) (FP32 accumulation).
__device__ __forceinline__ void qk_mx_step2(uint32_t page0_s, uint32_t page1_s, uint32_t scale_off, int g,
                                            uint32_t act_s, uint32_t act_stride, uint32_t scl_s, int act_group, int lane,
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
  run0[0] = fmaf(d0[0], sa0_lo * sb_lo, run0[0]);
  run0[1] = fmaf(d0[1], sa0_lo * sb_hi, run0[1]);
  run0[2] = fmaf(d0[2], sa0_hi * sb_lo, run0[2]);
  run0[3] = fmaf(d0[3], sa0_hi * sb_hi, run0[3]);
  run1[0] = fmaf(d1[0], sa1_lo * sb_lo, run1[0]);
  run1[1] = fmaf(d1[1], sa1_lo * sb_hi, run1[1]);
  run1[2] = fmaf(d1[2], sa1_hi * sb_lo, run1[2]);
  run1[3] = fmaf(d1[3], sa1_hi * sb_hi, run1[3]);
}

// Dual-tile CTAs retain both contiguous K partials until exit. Store both warp slabs into the
// 32-row fold layout, then publish them with one barrier pair.
__device__ __forceinline__ void qk_flush2(uint8_t* smem, uint8_t* arena, int tile0, int slot0, int tile1,
                                          int slot1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float* fold = reinterpret_cast<float*>(smem + proj::kFoldOff);
  store_partial(fold, 32, warp, 0, lane, run0);
  store_partial(fold, 32, warp, 1, lane, run1);
  consumer_sync();
  const int tok = tid >> 5, row = tid & 31;
  const int tile = row < 16 ? tile0 : tile1;
  const int slot = row < 16 ? slot0 : slot1;
  float* dst = reinterpret_cast<float*>(arena + arena::kQkPart) +
               (size_t(tile) * 3 + slot) * (kQ * 16);
  dst[tok * 16 + (row & 15)] = fold_partials(fold, 32, tok, row);
  consumer_sync();
}

// A four-item CTA can straddle two adjacent tile pairs. Its first pair's warp slabs remain live in
// the otherwise-dead upper half of projection scratch while the second pair computes.
__device__ __forceinline__ void qk_flush4(uint8_t* smem, uint8_t* arena, int h, int lc,
                                          int pair0, int pair1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float* fold = reinterpret_cast<float*>(smem + proj::kFoldOff);
  store_partial(fold, 64, warp, 2, lane, run0);
  store_partial(fold, 64, warp, 3, lane, run1);
  consumer_sync();
  for (int i = tid; i < kQ * 64; i += kConsumerThreads) {
    const int tok = i >> 6, row = i & 63;
    const int pair = row < 32 ? pair0 : pair1;
    const int rel = row & 31;
    const int tile = 16 * h + 2 * pair + (rel >> 4);
    const int slot = qk_pair_slot(h, lc, pair);
    float* dst = reinterpret_cast<float*>(arena + arena::kQkPart) +
                 (size_t(tile) * 3 + slot) * (kQ * 16);
    dst[tok * 16 + (rel & 15)] = fold_partials(fold, 64, tok, row);
  }
  consumer_sync();
}

// Arrive on this head-slot's completion counter and return the head id from the CTA that contributes the
// last partial of the epoch. The acquire part of the RMW observes the release sequence from every
// earlier contributor, so that CTA may consume all head partials without a second counter poll.
__device__ __forceinline__ int qk_arrive_last(uint8_t* smem, uint8_t* arena, int h, uint32_t epoch, int tid) {
  int* last = reinterpret_cast<int*>(smem + proj::kRedOff);
  if (tid == 0) {
    uint32_t old;
    uint32_t* word = Counter::at(arena, kCntHead + h).word;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(word) : "memory");
    *last = old + 1u == qk_head_arrivals(h) * epoch ? h : -1;
  }
  consumer_sync();
  return *last;
}

__device__ __forceinline__ int op_proj(const DenseArgs& a, Consumer& cons, uint8_t* smem, uint8_t* arena,
                                       uint32_t xq_bar, uint32_t epoch, int cta, int tid, int lane, int warp) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  const int nitems = end - begin;
  const int ks0 = begin % kProjPages;
  const int first = min(nitems, kProjPages - ks0);
  const int second = nitems - first;
  const uint32_t act_stride = uint32_t(nitems * kProjPageK + 16);
  // Stage only this CTA's three or four K slices of xq. Wrapped ranges use a second contiguous copy; the acquired
  // current-invocation xq writes are explicitly ordered into the async proxy before the bulk reads.
  if (tid == 0) {
    asm volatile("fence.proxy.async.global;" ::: "memory");
    constexpr uint32_t kScaleBytesPerSlice = kQkGroups * kMmaTok;
    const uint32_t bytes = uint32_t(nitems) * (uint32_t(kQ * kProjPageK) + kScaleBytesPerSlice);
    mbar_arrive_expect_tx(xq_bar, bytes);
#pragma unroll
    for (int r = 0; r < kQ; ++r) {
      const uint32_t dst = smem_u32(smem + proj::kActOff) + uint32_t(r) * act_stride;
      const uint8_t* src = arena + arena::kXqAttn + size_t(r) * kH;
      bulk_g2s(dst, src + ks0 * kProjPageK, uint32_t(first * kProjPageK), xq_bar);
      if (second) bulk_g2s(dst + uint32_t(first * kProjPageK), src,
                           uint32_t(second * kProjPageK), xq_bar);
    }
    const uint32_t sdst = smem_u32(smem + proj::kActScaleOff);
    bulk_g2s(sdst, arena + arena::kXqAttnScales + uint32_t(ks0) * kScaleBytesPerSlice,
             uint32_t(first) * kScaleBytesPerSlice, xq_bar);
    if (second) bulk_g2s(sdst + uint32_t(first) * kScaleBytesPerSlice, arena + arena::kXqAttnScales,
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
      float* fold = reinterpret_cast<float*>(smem + proj::kFoldOff);
      store_partial(fold, 64, warp, 0, lane, run0);
      store_partial(fold, 64, warp, 1, lane, run1);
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
// QKFIN on each head-slot's last-arriving PROJ CTA: fold the head's 16 tiles in K order, BF16 round,
// then Q (h < 8): torch-order norm statistics, norm / RoPE / E4M3 -> arena kQ8 (m16n8k32 A-fragment image, tile
// tok >> 1, row (tok & 1) * 8 + h); K (h == 8): norm / RoPE / E4M3 -> k_cache[P + tok]; V (h == 9): E4M3(Vp) ->
// v_cache[P + tok] (no norm, no RoPE). Gamma and the 8 tokens' rope rows are prefetched into smem.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kMmaTok * 16 * 4;   // bf16 [8 tok][256] (reserved)
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;                             // f32 [8 tok][64] (cos | sin)
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4;                            // bf16 [256]
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");

// Reproduce torch's D=256 BF16 sum-of-squares order directly from the eight values owned by each
// lane. Torch lane l consumes float4 vectors l and l+32; those live in projection lanes l/2 and
// 16+l/2. The reference normalizes q as [8, 8, 256] (64 outputs -> 32-lane reduce rows) and k as
// [8, 1, 256] (8 outputs -> 64-lane rows).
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

__device__ __forceinline__ void op_qkfin(const DenseArgs& a, uint8_t* smem, uint8_t* arena, int cta, int h,
                                         int tid, int lane, int warp) {
  const bool is_k = (h == kKHead), is_v = (h == kVHead);
  // prefetch gamma + rope rows into smem (the V head needs neither; the loads are harmless and uniform)
  __nv_bfloat16* gamma_s = reinterpret_cast<__nv_bfloat16*>(smem + kQfGammaOff);
  {
    const __nv_bfloat16* gamma = is_k ? a.k_gamma : a.q_gamma;
    if (tid < kD / 8) reinterpret_cast<uint4*>(gamma_s)[tid] = reinterpret_cast<const uint4*>(gamma)[tid];
    float* rope_s = reinterpret_cast<float*>(smem + kQfRopeOff);
    if (tid < kQ * 16) {
      const int t = tid >> 4, i = tid & 15;
      reinterpret_cast<uint4*>(rope_s + t * kR)[i] = reinterpret_cast<const uint4*>(a.rope + a.positions[t] * kR)[i];
    }
  }
  consumer_sync();   // the last-arrival CTA observed every head partial through the acq_rel RMW of qk_arrive_last
  // thread -> (tok = warp, dims d = lane*8 .. +8): fold the 2..3 tile partials in K order,
  // then retain the logical BF16 projection boundary in registers.
  const int tok = warp, r0 = (lane & 1) * 8;
  const int ti = 16 * h + (lane >> 1);
  uint4 raw;
  {
    const float* part = reinterpret_cast<const float*>(arena + arena::kQkPart) + (size_t(ti) * 3) * (kQ * 16) + tok * 16 + r0;
    float4 v0 = reinterpret_cast<const float4*>(part)[0];
    float4 v1 = reinterpret_cast<const float4*>(part)[1];
    const int slots = qk_tile_slots(ti);
#pragma unroll
    for (int s = 1; s < 3; ++s) {
      if (s < slots) {
        const float4 w0 = reinterpret_cast<const float4*>(part + s * kQ * 16)[0];
        const float4 w1 = reinterpret_cast<const float4*>(part + s * kQ * 16)[1];
        v0.x = __fadd_rn(v0.x, w0.x); v0.y = __fadd_rn(v0.y, w0.y); v0.z = __fadd_rn(v0.z, w0.z); v0.w = __fadd_rn(v0.w, w0.w);
        v1.x = __fadd_rn(v1.x, w1.x); v1.y = __fadd_rn(v1.y, w1.y); v1.z = __fadd_rn(v1.z, w1.z); v1.w = __fadd_rn(v1.w, w1.w);
      }
    }
    raw.x = pack_bf16x2(v0.x, v0.y); raw.y = pack_bf16x2(v0.z, v0.w);
    raw.z = pack_bf16x2(v1.x, v1.y); raw.w = pack_bf16x2(v1.z, v1.w);
  }
  if (is_v) {
    // V8 = E4M3(Vp): the BF16 projection value straight to the public cache row (no norm, no RoPE, v_scale = 1.0).
    const uint32_t vlo = e4m3x2_from_f32(bf16_lo(raw.x), bf16_hi(raw.x)) |
                         (e4m3x2_from_f32(bf16_lo(raw.y), bf16_hi(raw.y)) << 16);
    const uint32_t vhi = e4m3x2_from_f32(bf16_lo(raw.z), bf16_hi(raw.z)) |
                         (e4m3x2_from_f32(bf16_lo(raw.w), bf16_hi(raw.w)) << 16);
    uint8_t* row_c = a.v_cache + (size_t(past_of(a)) + tok) * kV + lane * 8;
    *reinterpret_cast<uint2*>(row_c) = make_uint2(vlo, vhi);
  } else {
    static_assert(torch_reduce_bw(kQ * kHeadsPerRank, kD) == 32 && torch_reduce_bw(kQ, kD) == 64, "qk norm layouts");
    const float mean = qk_torch_mean(raw, is_k, lane);
    const float rs = gemma_rs_mean(mean, kRmsNormEps);   // eps = rms_norm_eps
    float v[8], n[8];
    {
      const uint4 gg = *reinterpret_cast<const uint4*>(gamma_s + lane * 8);
      const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        n[2 * j] = gemma_apply(bf16_lo(rw[j]), rs, bf16_lo(gw[j]));
        n[2 * j + 1] = gemma_apply(bf16_hi(rw[j]), rs, bf16_hi(gw[j]));
      }
    }
    // RoPE on dims [0,32) paired with [32,64): lanes 0..3 hold a (dims 0..31), lanes 4..7 hold b (32..63).
    const float* rope_s = reinterpret_cast<const float*>(smem + kQfRopeOff) + tok * kR;
    if (lane < 8) {
      const bool lo = lane < 4;
      const int partner = lo ? lane + 4 : lane - 4;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
        const int d = (lo ? lane : lane - 4) * 8 + i;           // 0..31
        const float c = rope_s[d], s = rope_s[32 + d];
        float oa, ob;
        if (lo) { rope_pair(n[i], other, c, s, oa, ob); v[i] = oa; }
        else    { rope_pair(other, n[i], c, s, oa, ob); v[i] = ob; }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = n[i];
    }
    // Q8 = E4M3(Qr), K8 = E4M3(Kr) straight from the BF16 rotated values (unit scales, no division).
    const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) |
                         (e4m3x2_from_f32(v[2], v[3]) << 16);
    const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) |
                         (e4m3x2_from_f32(v[6], v[7]) << 16);
    if (is_k) {
      // public cache row P + tok, dims lane*8..
      uint8_t* row_c = a.k_cache + (size_t(past_of(a)) + tok) * kD + lane * 8;
      *reinterpret_cast<uint2*>(row_c) = make_uint2(qlo, qhi);
    } else {
      // A-fragment image: tile = tok >> 1, row rr = (tok & 1) * 8 + h, group d/32 = lane/4, kk = d%32 = (lane&3)*8 + i.
      // Bytes i = 0..3 and 4..7 are frag-consecutive -> two u32 stores.
      uint8_t* q = arena + arena::kQ8 + size_t(tok >> 1) * (8 * kFragBytes) + (lane >> 2) * kFragBytes;
      const int rr = (tok & 1) * 8 + h;
      const int k0 = (lane & 3) * 8;
      *reinterpret_cast<uint32_t*>(q + frag_byte(rr, k0)) = qlo;
      *reinterpret_cast<uint32_t*>(q + frag_byte(rr, k0 + 4)) = qhi;
    }
  }
  consumer_sync();
  // The K / V heads' ordinary global cache stores feed ATTN cp.async.bulk panel reads. Publish those
  // generic-proxy writes to the async proxy before the release counter; the aggregate QK-ready acquire then
  // carries this ordering to every panel issuer.
  if ((is_k || is_v) && tid == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
  Counter::at(arena, kCntQkReady).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// ATTN: split schedule. n = past + kQ keys live in nb = ceil(n / 8) blocks of 8 consecutive cache rows; split s of
// the kSplits CTAs owns blocks [nb s / kSplits, nb (s+1) / kSplits) and streams them in chunks of 8 blocks (64 keys,
// one ring item of 8 K panels + 8 V panels). Chunk slot (nt, n) (QK N-tile nt = 0..7, column n = 0..7) lives in
// panel kv_panel_of(nt, n), row nt and is key 8 (blk0 + panel) + nt. Panels of blocks beyond the split's end copy
// the last valid block (finite bytes, masked by P8 = 0); rows beyond past + 7 are clamped to past + 7.
// ---------------------------------------------------------------------------------------------------
struct SplitRange { int blk_begin, blk_end; };
// Approximate 2^x at the softmax only; no .ftz modifier (gradual underflow kept).
__device__ __forceinline__ float softmax_exp2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ int kv_blocks_total(int past) {
  return int((int64_t(past) + kQ + kKvBlock - 1) / kKvBlock);
}
__device__ __forceinline__ SplitRange split_range(int past, int s) {
  const int nb = kv_blocks_total(past);
  const int nc = (nb + kKvPanels - 1) / kKvPanels;
  const int ns = min(kSplits, nc);
  if (s >= ns) return SplitRange{nb, nb};
  // For one-chunk live splits the quotient is exactly s. Otherwise its
  // denominator is the compile-time CTA count, with wide products.
  const int c0 = nc <= kSplits ? s : int((int64_t(nc) * s) / kSplits);
  const int c1 = nc <= kSplits ? s + 1 : int((int64_t(nc) * (s + 1)) / kSplits);
  return SplitRange{kKvPanels * c0, min(nb, kKvPanels * c1)};
}
// The short body is selected only for nc <= kSplits * kRingSlots, so these 32-bit products are bounded.
__device__ __forceinline__ SplitRange split_range_short(int past, int s) {
  const int nb = (past + kQ + kKvBlock - 1) / kKvBlock;
  const int nc = (nb + kKvPanels - 1) / kKvPanels;
  const int ns = min(kSplits, nc);
  if (s >= ns) return SplitRange{nb, nb};
  const int c0 = (nc * s) / ns, c1 = (nc * (s + 1)) / ns;
  return SplitRange{kKvPanels * c0, min(nb, kKvPanels * c1)};
}
__device__ __forceinline__ int split_chunks(const SplitRange& r) {
  return (r.blk_end - r.blk_begin + kKvPanels - 1) / kKvPanels;
}
__device__ __forceinline__ int kv_panel_of(int nt, int n) { return (n + 4 * (nt & 1)) & 7; }

// Native 128-key scratch. OWNER may alias the top V bytes only after OReady,
// whose split/merge chain retires all ATTN readers. The short body uses only Q.
constexpr uint32_t kAQ8Off = 0;
constexpr uint32_t kAQ8Bytes = 16384;
constexpr uint32_t kAP8XOff = 48 * 1024;       // P [64][128], 8 KiB
constexpr uint32_t kAEnd = kAP8XOff + 8192;
constexpr uint32_t kAVTcOff = kAEnd;          // V [256][128], 32 KiB
constexpr uint32_t kARowMaxOff = kAVTcOff + 32768;
constexpr uint32_t kALPartOff = kARowMaxOff + 2 * kAttnRows * 4;
static_assert(kALPartOff + 2 * kAttnRows * 4 <= kOpScratchBytes, "128-key scratch fits");

// Producer warps of an ATTN CTA: stream the split's chunks. Chunks whose keys are all history (< past) do not depend on
// QKFIN; up to kRingSlots of them are issued before the qk_ready acquire (the consumers release no item before they
// have Q8, so a fifth item would deadlock). Warp 0 lane 0 then spins on kCntQkReady and the acquire is handed to the
// consumers through barrier 4 (they stage the Q8 image after it).
__device__ __forceinline__ void produce_attn(const DenseArgs& a, Producer& prod, uint8_t* arena, uint32_t epoch, int cta) {
  const int past = past_of(a);
  const SplitRange r = split_range_short(past, cta);
  const int nchunks = split_chunks(r);
  const int ptid = prod.ptid;
  const int max_row = past + kQ - 1;   // rows beyond the appended window are not read
  bool handed = false;
  const auto handoff = [&]() {
    if (ptid == 0) Counter::at(arena, kCntQkReady).spin(uint32_t(kProjHeads) * epoch);
    producer_sync();                                                       // acquire visible to all producers
    asm volatile("barrier.cta.arrive 4, %0;" :: "n"(kBlock) : "memory");  // consumers may stage Q8 (bar.sync 4)
    handed = true;
  };
#pragma unroll 1
  for (int j = 0; j < nchunks; ++j) {
    const int blk_last = min(r.blk_begin + kKvPanels * (j + 1), r.blk_end) - 1;   // last valid block of the chunk
    const bool needs_current = (blk_last + 1) * kKvBlock > past;                // some key >= past: QKFIN rows
    if (!handed && (j >= kRingSlots || needs_current)) handoff();
    const uint32_t item = prod.item;
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
    prod.wait_empty();
    if (ptid == 0) mbar_arrive_expect_tx(full, kKvItemTxBytes);
    else if ((ptid & 31) == 0) mbar_arrive(full);
    if (ptid < 2 * kKvPanels) {   // 16 panel issuers: 0..7 K panels, 8..15 V panels
      const int p = ptid & 7;
      const bool isv = ptid >= kKvPanels;
      int blk = r.blk_begin + kKvPanels * j + p;
      if (blk > blk_last) blk = blk_last;                 // beyond the range: finite duplicate bytes (masked)
      const uint8_t* cache = isv ? a.v_cache : a.k_cache;
      const uint32_t dst = dst0 + (isv ? kKvVOff : 0u) + uint32_t(p) * kKvPanelStride;
      const int row0 = blk * kKvBlock;
      if (row0 + kKvBlock - 1 <= max_row) {
        bulk_g2s_hint(dst, cache + size_t(row0) * kD, kKvPanelBytes, full, prod.policy);
      } else {
#pragma unroll 1
        for (int rr = 0; rr < kKvBlock; ++rr) {
          const int row = min(row0 + rr, max_row);
          bulk_g2s_hint(dst + uint32_t(rr) * kD, cache + size_t(row) * kD, kD, full, prod.policy);
        }
      }
    }
    ++prod.item;
  }
  if (!handed) handoff();   // consumers always wait on barrier 4 (also for a split without chunks)
}

#include "attn_tcqk.cuh"
#include "attn_warp.cuh"

// Consumer side of the native body (op_attn): per 128-key group j = ring items 2 j and 2 j + 1 of the split (an odd
// tail uses its single item for both halves, the second half fully masked). Warp w = (mt = w & 3, kh = w >> 2) owns
// attention rows 16 mt .. 16 mt + 15 (lane g = lane >> 2 holds row0 = 16 mt + g = (token 2 mt, head g) and row1 =
// row0 + 8 = token 2 mt + 1) and key half kh (64 keys) of the tile. Per group:
//   1. tid 0 acquires K-ready (the producer packers' canonical K stage); a consumer barrier publishes it and retires the
//      previous group's TMEM readers; warp 0 issues eight M64N128K32 QK MMAs over the canonical Q image into TMEM and
//      commits to qk_bar (its completion releases K-empty); every warp loads its 16 x 64 scores, ms = RN(c S) masked
//      (-inf) for keys beyond the split or > past + tok (dense causality: row i attends keys <= past + i)
//   2. row maxima over both key halves (lane shuffles + the partner half through smem, barrier A) -> m_new = max(m_run, m_tile)
//   3. alpha = 2^(m_run - m_new), p = 2^(ms - m_new), l_run = alpha l_run + sum p (FP32), P8 = E4M3(p) (no rebias; p <= 1
//      relative to the running maximum); P8 and the V operand (ldmatrix.trans of the V panels, all warps) go to
//      the P / V core matrices, fenced into the async proxy, then barrier B (also retires the score loads)
//   4. warp 0 issues four M64N256K32 PV MMAs (TMEM accumulators) and commits to pv_bar; both ring items are released at
//      once (their only remaining readers are the committed MMAs on the disjoint core matrices); O = alpha O while the
//      MMAs run, then O += this warp's 128 value dims of the TMEM tile
// After the last group the FP32 (O_s, m_s, l_s) of the split are published to arena kDensePart / kAttnStats.
__device__ __forceinline__ void op_attn(const DenseArgs& a, Consumer& cons, uint8_t* smem, uint8_t* arena,
                                        uint32_t tmem_base, uint32_t pv_bar,
                                        uint32_t qk_bar, uint32_t k_ready, uint32_t k_empty,
                                        int cta, int tid, int lane, int warp) {
  const int past = past_of(a);
  const SplitRange r = split_range(past, cta);
  const int nchunks = split_chunks(r);
  const int mt = warp & 3, kh = warp >> 2, g = lane >> 2, t = lane & 3;
  const int row0 = 16 * mt + g, row1 = row0 + 8;
  const int qpos0 = past + 2 * mt, qpos1 = qpos0 + 1;       // row i attends keys <= past + i
  const float c = __uint_as_float(kAttnLog2ScaleBits);
  float* rowmax_s = reinterpret_cast<float*>(smem + kARowMaxOff);
  float* lpart_s = reinterpret_cast<float*>(smem + kALPartOff);
  const uint32_t pcore_s = smem_u32(smem + kAP8XOff);
  const uint32_t vcore_s = smem_u32(smem + kAVTcOff);

  asm volatile("barrier.cta.sync 4, %0;" :: "n"(kBlock) : "memory");   // producer acquired qk_ready
  if (nchunks > 0) {
    const uint4* src = reinterpret_cast<const uint4*>(arena + arena::kQ8);
    const uint32_t dst = smem_u32(smem + kAQ8Off);
    for (int i = tid; i < int(kAQ8Bytes / 16); i += kConsumerThreads) {
      const uint4 v = src[i];
      const int tile = i >> 8, grp = (i >> 5) & 7, qlane = i & 31;
      const uint32_t d = dst + uint32_t(grp) * 2048u + uint32_t(tile) * 256u
                            + uint32_t(qlane >> 2) * 16u + uint32_t(qlane & 3) * 4u;
      sts_u32(d, v.x); sts_u32(d + 128u, v.y);
      sts_u32(d + 1024u, v.z); sts_u32(d + 1152u, v.w);
    }
    fence_proxy_async();  // Every canonical Q writer precedes the async QK reader.
    consumer_sync();
  }
  const uint32_t q8_s = smem_u32(smem + kAQ8Off);
  uint32_t voff[2];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    // ldmatrix lane l supplies the V row of PV k-index l of K-step ks: k = 4 t' + j (+16 for lanes >= 16) <->
    // QK (N-tile 4 ks + 2 (l >> 4) + (j >> 1), column 2 t' + (j & 1)) -- the C -> A fragment reuse permutation.
    const int NTp = 4 * ks + 2 * (lane >> 4) + ((lane & 3) >> 1);
    const int np = 2 * ((lane >> 2) & 3) + (lane & 1);
    voff[ks] = kKvVOff + uint32_t(kv_panel_of(NTp, np)) * kKvPanelStride + uint32_t(NTp) * kD + uint32_t(kh) * 128u;
  }
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float mrun0 = -INFINITY, mrun1 = -INFINITY, lrun0 = 0.f, lrun1 = 0.f;

#pragma unroll 1
  for (int j = 0; j < (nchunks + 1) / 2; ++j) {
    const int blk0 = r.blk_begin + 2 * kKvPanels * j;
    const uint32_t kv_s = cons.acquire();
    const bool has_second = 2 * j + 1 < nchunks;
    const uint32_t item1 = cons.item + 1u, slot1 = item1 & (kRingSlots - 1);
    if (has_second) mbar_wait(cons.ring.full_s + slot1 * 8u, (item1 >> 2) & 1u);
    const uint32_t kv_s1 = has_second ? cons.ring.slot_addr(item1) : kv_s;
    // ---- 1. QK: native M64N128 over two panel items, with producer-packed K ----
    const uint32_t stage = uint32_t(j & (kATcKStages - 1));
    if (tid == 0) mbar_wait(k_ready + stage * 8u, uint32_t(j & 1));
    // Also retire every previous PV TMEM reader before QK overwrites its columns.
    consumer_sync();
    if (warp == 0) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint64_t qa = tc_smem_desc_kmajor(q8_s);
      const uint64_t kb = pv_desc(smem_u32(smem + kATcKOff), 128);
#pragma unroll
      for (int grp = 0; grp < kD / 32; ++grp)
        tc_mma_f8_m64n128(tmem_base, qa + uint64_t(128 * grp), kb + uint64_t(256 * grp), grp != 0);
      if (elect_one_sync())
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(qk_bar) : "memory");
    }
    float alpha0 = 1.f, alpha1 = 1.f;
    mbar_wait(qk_bar, uint32_t(j & 1));
    if (tid == 0) mbar_arrive(k_empty + stage * 8u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t scores[32];
    tc_ld_16x256b_x8(tmem_base + (uint32_t(mt * 32) << 16) + uint32_t(kh * 64), scores);
    tc_wait_ld();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    float ms[8][4];
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const int blk = blk0 + kh * kKvPanels + kv_panel_of(nt, 2 * t + cc);
        const int key = blk * kKvBlock + nt;
        const bool live = blk < r.blk_end;
        ms[nt][cc] = live && key <= qpos0 ? __fmul_rn(__uint_as_float(scores[4 * nt + cc]), c) : -INFINITY;
        ms[nt][2 + cc] = live && key <= qpos1 ? __fmul_rn(__uint_as_float(scores[4 * nt + 2 + cc]), c) : -INFINITY;
        m0 = fmaxf(m0, ms[nt][cc]); m1 = fmaxf(m1, ms[nt][2 + cc]);
      }
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
    if (t == 0) { rowmax_s[kh * kAttnRows + row0] = m0; rowmax_s[kh * kAttnRows + row1] = m1; }
    consumer_sync();  // A: complete maxima over the two 64-key halves.
    const float mn0 = fmaxf(mrun0, fmaxf(m0, rowmax_s[(kh ^ 1) * kAttnRows + row0]));
    const float mn1 = fmaxf(mrun1, fmaxf(m1, rowmax_s[(kh ^ 1) * kAttnRows + row1]));
    alpha0 = mn0 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun0, mn0));
    alpha1 = mn1 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun1, mn1));
    uint32_t p0[8], p1[8];
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float p00 = ms[nt][0] != -INFINITY ? softmax_exp2(__fsub_rn(ms[nt][0], mn0)) : 0.f;
      const float p01 = ms[nt][1] != -INFINITY ? softmax_exp2(__fsub_rn(ms[nt][1], mn0)) : 0.f;
      const float p10 = ms[nt][2] != -INFINITY ? softmax_exp2(__fsub_rn(ms[nt][2], mn1)) : 0.f;
      const float p11 = ms[nt][3] != -INFINITY ? softmax_exp2(__fsub_rn(ms[nt][3], mn1)) : 0.f;
      l0 = __fadd_rn(l0, __fadd_rn(p00, p01)); l1 = __fadd_rn(l1, __fadd_rn(p10, p11));
      p0[nt] = e4m3x2_from_f32(p00, p01); p1[nt] = e4m3x2_from_f32(p10, p11);
    }
    l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 1));
    l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, 2));
    l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 1));
    l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, 2));
    if (t == 0) { lpart_s[kh * kAttnRows + row0] = l0; lpart_s[kh * kAttnRows + row1] = l1; }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t pdst = pcore_s + uint32_t(2 * kh + ks) * 2048u + uint32_t(mt) * 256u
                           + uint32_t(g) * 16u + uint32_t(t) * 4u;
      sts_u32(pdst, p0[4 * ks] | (p0[4 * ks + 1] << 16));
      sts_u32(pdst + 128u, p1[4 * ks] | (p1[4 * ks + 1] << 16));
      sts_u32(pdst + 1024u, p0[4 * ks + 2] | (p0[4 * ks + 3] << 16));
      sts_u32(pdst + 1152u, p1[4 * ks + 2] | (p1[4 * ks + 3] << 16));
    }
    // Pack V once per CTA, partitioning the 256 value dimensions over warps.
    // The ldmatrix permutation matches the P8 K-fragment key order exactly.
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
      for (int pr = 0; pr < 2; ++pr) {
        const uint32_t va = (ks < 2 ? kv_s : kv_s1) + voff[ks & 1] - uint32_t(kh) * 128u
                            + uint32_t(warp) * 32u + uint32_t(pr) * 16u;
        const uint4 v = ldsm_32x16_trans_b8(va);
        const uint32_t vd = vcore_s + uint32_t(ks) * 8192u
          + uint32_t(warp * 4 + pr * 2) * 128u + uint32_t(g) * 16u + uint32_t(t) * 4u;
        sts_u32(vd, v.x); sts_u32(vd + 128u, v.y);
        sts_u32(vd + 4096u, v.z); sts_u32(vd + 4224u, v.w);
      }
    }
    fence_proxy_async();  // Every P8/V writer fences before the publishing barrier.
    consumer_sync();      // B: complete P8/V, denominator halves, and score-TMEM reader retirement.
    if (warp == 0) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint64_t pa = pv_desc(pcore_s, 64), vb = pv_desc(vcore_s, 256);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        pv_mma(tmem_base, pa + uint64_t(128 * ks), vb + uint64_t(512 * ks), ks != 0);
      if (pv_elect())
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(pv_bar) : "memory");
    }
    // Both ring items have no readers after V is packed and PV is committed from disjoint core storage.
    // Retire them now so future cold copies overlap the TMEM wait/load and FP32 output update.
    cons.release(lane);
    if (has_second) cons.release(lane);
    if (kh == 0 && t == 0) {
      lrun0 = __fadd_rn(__fmul_rn(alpha0, lrun0), __fadd_rn(l0, lpart_s[kAttnRows + row0]));
      lrun1 = __fadd_rn(__fmul_rn(alpha1, lrun1), __fadd_rn(l1, lpart_s[kAttnRows + row1]));
    }
    mrun0 = mn0; mrun1 = mn1;
    // Rescale the old FP32 output while the asynchronous PV product runs.
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      o[nt][0] = __fmul_rn(o[nt][0], alpha0); o[nt][1] = __fmul_rn(o[nt][1], alpha0);
      o[nt][2] = __fmul_rn(o[nt][2], alpha1); o[nt][3] = __fmul_rn(o[nt][3], alpha1);
    }
    mbar_wait(pv_bar, uint32_t(j & 1));
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t pv[64];
    pv_load(tmem_base + (uint32_t(mt * 32) << 16) + uint32_t(kh * 128), pv);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
      for (int cc = 0; cc < 4; ++cc)
        o[nt][cc] = __fadd_rn(o[nt][cc], __uint_as_float(pv[4 * nt + cc]));
    }
  }

  // ---- publish the FP32 split partials ----
  if (nchunks > 0) {
    float* part0 = reinterpret_cast<float*>(arena + arena::part_off(cta, row0));
    float* part1 = reinterpret_cast<float*>(arena + arena::part_off(cta, row1));
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = kh * 128 + nt * 8 + 2 * t;
      *reinterpret_cast<float2*>(part0 + d) = make_float2(o[nt][0], o[nt][1]);
      *reinterpret_cast<float2*>(part1 + d) = make_float2(o[nt][2], o[nt][3]);
    }
    if (kh == 0 && t == 0) {
      *reinterpret_cast<float2*>(arena + arena::stats_off(cta, row0)) = make_float2(mrun0, lrun0);
      *reinterpret_cast<float2*>(arena + arena::stats_off(cta, row1)) = make_float2(mrun1, lrun1);
    }
  } else if (tid < kAttnRows) {
    // empty range (small P): dead statistics; COMBINE gives this split weight 0 and never reads its O_s
    *reinterpret_cast<float2*>(arena + arena::stats_off(cta, tid)) = make_float2(-INFINITY, 0.f);
  }
  consumer_sync();
  Counter::at(arena, kCntSplit).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// Merge + COMBINE on CTAs 0..63: row = cta = (tok = cta >> 3, head = cta & 7). Flash-decoding merge of the
// kSplits FP32 partials: M = max_s m_s, w_s = 2^(m_s - M) (0 for a dead split), L = sum_s w_s l_s,
// out[d] = (sum_s w_s O_s[d]) / L (FP32 fma chain in split order, one IEEE division), attention = B(out); then
// Oq = Qmx(B(attention)) over the eight 32-dim groups of this head -> arena kOPayload [group][tok][32] in the OPROJ
// B-fragment byte order, kOScales [group][tok].
// ---------------------------------------------------------------------------------------------------
constexpr int kCStoredSplits = 160;
constexpr uint32_t kCWOff = 0;                               // f32 w_s [kSplits]
constexpr uint32_t kCWLOff = kCWOff + kCStoredSplits * 4;    // f32 w_s * l_s [kSplits]
constexpr uint32_t kCRedOff = kCWLOff + kCStoredSplits * 4;  // f32 [8] warp maxima
constexpr uint32_t kCLPartOff = 1408;                         // f32 [8] warp denominator subtotals
constexpr int kCombineGroups = kConsumerThreads / 8;          // 32 independent eight-lane split groups
constexpr uint32_t kCFoldOff = 2048;                          // f32 [32 group][256 dim] numerator subtotals
static_assert(kCFoldOff + kCombineGroups * kV * 4 <= kOpScratchBytes, "parallel COMBINE fold fits op scratch");
static_assert(kSplits <= kCStoredSplits && kSplits <= kConsumerThreads, "COMBINE: one thread per split");

__device__ __forceinline__ void op_combine(const DenseArgs& a, uint8_t* smem, uint8_t* arena, uint32_t epoch,
                                           int cta, int tid, int lane, int warp) {
  const int row = cta, tok = cta >> 3, head = cta & 7;
  Counter::at(arena, kCntSplit).wait(tid, uint32_t(kSplits) * epoch);
  float* w_s = reinterpret_cast<float*>(smem + kCWOff);
  float* wl_s = reinterpret_cast<float*>(smem + kCWLOff);
  float* red = reinterpret_cast<float*>(smem + kCRedOff);
  float m = -INFINITY, l = 0.f;
  if (tid < kSplits) {
    const float2 st = *reinterpret_cast<const float2*>(arena + arena::stats_off(tid, row));
    m = st.x; l = st.y;
  }
  const float wm = warp_max(m);
  if (lane == 0) red[warp] = wm;
  consumer_sync();
  float M = red[0];
#pragma unroll
  for (int w = 1; w < kConsumerWarps; ++w) M = fmaxf(M, red[w]);
  // W > 0 for every row: block 0 (key 0) is live for every token, so at least one split has a finite m_s.
  const float w = (tid < kSplits && m != -INFINITY) ? softmax_exp2(__fsub_rn(m, M)) : 0.f;
  if (tid < kSplits) { w_s[tid] = w; wl_s[tid] = __fmul_rn(w, l); }
  consumer_sync();

  // The denominator remains an eight-warp FP32 tree. Numerator subgroup g owns splits g, g+32, ... (3-4 splits);
  // each of its eight lanes carries eight aligned float4 dimension vectors, then publishes one 256-float plane.
  // Dead splits retain weight zero and never read unwritten O_s bytes.
  const int ls = warp + kConsumerWarps * lane;
  float lp = ls < kSplits ? wl_s[ls] : 0.f;
  lp = warp_sum(lp);
  float* lpart = reinterpret_cast<float*>(smem + kCLPartOff);
  if (lane == 0) lpart[warp] = lp;

  constexpr int kVecsPerLane = kV / (8 * 4);   // 8 float4 vectors per subgroup lane
  const int group = tid >> 3, glane = tid & 7;
  float4 subtotal[kVecsPerLane] = {};
#pragma unroll 1
  for (int s = group; s < kSplits; s += kCombineGroups) {
    const float ws = w_s[s];
    if (ws != 0.f) {
      const float* part = reinterpret_cast<const float*>(arena + arena::part_off(s, row));
#pragma unroll
      for (int q = 0; q < kVecsPerLane; ++q) {
        const float4 v4 = *reinterpret_cast<const float4*>(part + 4 * glane + 32 * q);
        subtotal[q].x = fmaf(ws, v4.x, subtotal[q].x);
        subtotal[q].y = fmaf(ws, v4.y, subtotal[q].y);
        subtotal[q].z = fmaf(ws, v4.z, subtotal[q].z);
        subtotal[q].w = fmaf(ws, v4.w, subtotal[q].w);
      }
    }
  }
  float* fold = reinterpret_cast<float*>(smem + kCFoldOff) + group * kV;
#pragma unroll
  for (int q = 0; q < kVecsPerLane; ++q)
    *reinterpret_cast<float4*>(fold + 4 * glane + 32 * q) = subtotal[q];
  consumer_sync();

  float L = lpart[0];
#pragma unroll
  for (int wpart = 1; wpart < kConsumerWarps; ++wpart) L = __fadd_rn(L, lpart[wpart]);
  float acc = reinterpret_cast<float*>(smem + kCFoldOff)[tid];
#pragma unroll
  for (int gpart = 1; gpart < kCombineGroups; ++gpart)
    acc = __fadd_rn(acc, reinterpret_cast<float*>(smem + kCFoldOff)[gpart * kV + tid]);
  const float outv = (L > 0.f) ? __fdiv_rn(acc, L) : 0.f;
  const float v = round_bf16(outv);                     // attention output = B(out), then Qmx
  const float amax = warp_max(fabsf(v));                // group = warp: dims 32 warp .. 32 warp + 31 of this head
  const int e = mx_exponent_bf16_value(amax);
  const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);   // zero-group flush
  const int gg = head * (kV / 32) + warp;               // global group of the flattened [8 heads x 256] row
  // Group-major private storage: within each 32-byte token fragment, pair the two 4-byte MMA B registers needed by
  // one OPROJ lane: [d0..3,d16..19], [d4..7,d20..23], ... (the reader fetches b0 / b1 as one uint2).
  const int pd = ((lane & 15) >> 2) * 8 + (lane >> 4) * 4 + (lane & 3);
  arena[arena::kOPayload + (size_t(gg) * kMmaTok + tok) * 32 + pd] = uint8_t(pb);
  if (lane == 0) arena[arena::kOScales + size_t(gg) * kMmaTok + tok] = uint8_t(mx_scale_byte(e));
  consumer_sync();
  Counter::at(arena, kCntOReady).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// OPROJ: 448 independent 16-row Wo tiles (page = 16 output rows x 2048 K = 64 groups). Main CTAs 0..111 compute
// tiles 0..2 of their own 64-row chunk; helpers 112..143 compute tile 3 of chunks 3 helper .. + 2; helpers 144..147
// the first three chunks of their four-chunk groups (96..98, 100..102, 104..106, 108..110); the producer-only CTAs
// 148..151 compute tile 3 of chunks 99, 103, 107, 111. Records: rows 0..47 (tiles 0..2) = records 0..7 of the main;
// rows 48..63 (tile 3) = records 8..10. BF16 rounding only after the complete local FP32 fold (Tb_r = B(T_r)).
// ---------------------------------------------------------------------------------------------------
constexpr int kOprojHelperCtas = 36;                           // consumer helpers 112..147, three pages each
constexpr int kOprojEnd = kOprojCtas + kOprojHelperCtas;       // 148: consumers stop here
constexpr int kOprojProdTailBase = kOprojEnd;                  // 148: producer-only one-page CTAs 148..151
constexpr int kOprojProdEnd = kGrid;                           // 152
constexpr int kOprojProdRegularHelpers = kOprojHelperCtas - 4; // 32: contiguous three-page helpers
constexpr int kOprojProdStridedHelpers = kOprojHelperCtas - kOprojProdRegularHelpers; // 4
static_assert(3 * kOprojProdRegularHelpers + 4 * kOprojProdStridedHelpers == kOprojCtas &&
              kOprojProdEnd - kOprojProdTailBase == kOprojProdStridedHelpers,
              "tile-3 chunks 0..111 covered exactly once");
constexpr int kOprojGroupsPerWarp = kOprojGroups / kConsumerWarps;   // 8
constexpr int kOprojFoldPitch = 68;                                  // bank-clean padded token pitch (64 rows + 4)
constexpr uint32_t kOFoldOff = 0;                                    // f32 [8 warps][8 tok][68] = 17408 B
static_assert(kOFoldOff + kConsumerWarps * kMmaTok * kOprojFoldPitch * 4 <= kOpScratchBytes, "oproj scratch fits");
static_assert(kOFoldOff + kConsumerWarps * kMmaTok * kOprojFoldPitch * 4 <= coll::kOwnerPrefetchOff,
              "consumer OPROJ fold and the producer owner slab are disjoint");

__device__ __forceinline__ int oproj_items(int cta) { return cta < kOprojProdTailBase ? 3 : 1; }
__device__ __forceinline__ int oproj_chunk(int cta, int item) {
  if (cta < kOprojCtas) return cta;
  const int helper = cta - kOprojCtas;
  if (cta < kOprojProdTailBase) {
    if (helper < kOprojProdRegularHelpers) return 3 * helper + item;
    return 3 * kOprojProdRegularHelpers + 4 * (helper - kOprojProdRegularHelpers) + item;
  }
  return 3 * kOprojProdRegularHelpers + 4 * (cta - kOprojProdTailBase) + 3;
}
__device__ __forceinline__ int oproj_tile(int cta, int item) { return cta < kOprojCtas ? item : 3; }

__device__ __forceinline__ void produce_oproj_pages(const DenseArgs& a, Producer& prod, int cta) {
#pragma unroll 1
  for (int item = 0; item < oproj_items(cta); ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * kOprojPageBytes, kOprojPageBytes);
  }
}

// One (group) step of the o_proj GEMV from a page in smem and the Oq activation in the arena.
__device__ __forceinline__ void oproj_step(uint32_t page_s, uint32_t scale_off, const uint8_t* act, const uint8_t* asc,
                                           int g, int lane, float (&run)[4]) {
  const int btok = lane >> 2, stok = (lane & 3) * 2;
  const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
  const uint2 bv = *reinterpret_cast<const uint2*>(act + (size_t(g) * kMmaTok + btok) * 32 + (lane & 3) * 8);
  const uint32_t sw = lds_u16(page_s + scale_off + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u);
  const uint32_t sv = *reinterpret_cast<const uint16_t*>(asc + size_t(g) * kMmaTok + stok);
  const float sa_lo = ue8m0_to_f32(sw & 0xffu), sa_hi = ue8m0_to_f32(sw >> 8);
  const float sb_lo = ue8m0_to_f32(sv & 0xffu), sb_hi = ue8m0_to_f32(sv >> 8);
  float d[4];
  qmma_zero(d, aw, bv.x, bv.y);
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}

// Fold the eight warp slabs of rows [r, r + 6) of token t and publish one BF16 record (six values).
__device__ __forceinline__ void oproj_publish_record(const DenseArgs& a, const float* fold, uint32_t epoch, int chunk,
                                                     int t, int rec, int r, int row_end) {
  float sum[kAttnRsRecElems] = {};
  uint32_t fw_s = smem_u32(fold + size_t(t) * kOprojFoldPitch + r);
  constexpr uint32_t kFoldWarpStride = kMmaTok * kOprojFoldPitch * sizeof(float);
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    uint2 v = lds_64(fw_s);
    sum[0] = __fadd_rn(sum[0], __uint_as_float(v.x));
    sum[1] = __fadd_rn(sum[1], __uint_as_float(v.y));
    v = lds_64(fw_s + 8u);
    sum[2] = __fadd_rn(sum[2], __uint_as_float(v.x));
    sum[3] = __fadd_rn(sum[3], __uint_as_float(v.y));
    if (r + 4 < row_end) {
      v = lds_64(fw_s + 16u);
      sum[4] = __fadd_rn(sum[4], __uint_as_float(v.x));
      sum[5] = __fadd_rn(sum[5], __uint_as_float(v.y));
    }
    fw_s += kFoldWarpStride;
  }
  const int owner = chunk / 7, cprime = chunk - owner * 7;
  st_rec(a.peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, t, rec),
         pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]),
         pack_bf16x2(sum[4], sum[5]), epoch);
}

// Production CTAs 148..151 each own one tile-3 page, computed on their four producer warps (their consumer warps have
// no OPROJ role). Producer warp p accumulates the logical consumer warps p and p + 4 (groups 8 w .. 8 w + 7 each) as
// two independent FP32 chains and stores them into rows 48..63 of the eight fold slabs; the records then use the
// same eight-way fold order as the consumer path.
__device__ __forceinline__ void produce_oproj_tail4(const DenseArgs& a, Producer& prod, uint8_t* smem,
                                                    uint8_t* arena, uint32_t epoch, int cta, int ptid) {
  const int lane = ptid & 31, pwarp = ptid >> 5;
  const uint32_t item = prod.item - 1u;             // the dedicated tail page is this CTA's final item
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.full_s + slot * 8u, (item >> 2) & 1u);
  const uint32_t page_s = prod.ring.ring_s + slot * kRingSlotBytes;

  if (ptid == 0) Counter::at(arena, kCntOReady).spin(uint32_t(kQ * kHeadsPerRank) * epoch);
  producer_sync();                                  // propagate the OReady acquire to all four warps

  const uint8_t* act = arena + arena::kOPayload;    // [group][token][32]
  const uint8_t* asc = arena + arena::kOScales;     // [group][token]
  constexpr uint32_t scale_off = page_scale_off(1, kOprojGroups);
  const int w0 = pwarp, w1 = pwarp + kProducerWarps;
  float run0[4] = {0.f, 0.f, 0.f, 0.f};
  float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kOprojGroupsPerWarp; ++i) {
    oproj_step(page_s, scale_off, act, asc, w0 * kOprojGroupsPerWarp + i, lane, run0);
    oproj_step(page_s, scale_off, act, asc, w1 * kOprojGroupsPerWarp + i, lane, run1);
  }
  float* fold = reinterpret_cast<float*>(smem + kOFoldOff);
  store_partial(fold, kOprojFoldPitch, w0, 3, lane, run0);
  store_partial(fold, kOprojFoldPitch, w1, 3, lane, run1);
  producer_sync();                                  // publish all eight logical fold planes
  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  if (ptid < kQ * kHelperRecords) {
    const int t = ptid / kHelperRecords;
    const int rec_local = ptid - t * kHelperRecords;
    oproj_publish_record(a, fold, epoch, oproj_chunk(cta, 0), t, kMainRecords + rec_local,
                         48 + kAttnRsRecElems * rec_local, 64);
  }
}

__device__ __forceinline__ void op_oproj(const DenseArgs& a, Consumer& cons, uint8_t* smem, uint8_t* arena,
                                         uint32_t epoch, int cta, int tid, int lane, int warp) {
  const int nitems = oproj_items(cta);
  Counter::at(arena, kCntOReady).wait(tid, uint32_t(kQ * kHeadsPerRank) * epoch);
  const uint8_t* act = arena + arena::kOPayload;
  const uint8_t* asc = arena + arena::kOScales;
  constexpr uint32_t scale_off = page_scale_off(1, kOprojGroups);
  const int g0 = warp * kOprojGroupsPerWarp;
  float* fold = reinterpret_cast<float*>(smem + kOFoldOff);
#pragma unroll 1
  for (int item = 0; item < nitems; ++item) {
    const uint32_t page_s = cons.acquire();
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kOprojGroupsPerWarp; ++i) oproj_step(page_s, scale_off, act, asc, g0 + i, lane, run);
    cons.skip_release();                            // terminal pages: the slots are never reused
    store_partial(fold, kOprojFoldPitch, warp, item, lane, run);
  }
  consumer_sync();
  // Fused FP32 fold + BF16 wire publication. Mains own rows 0..47 (records 0..7), helpers rows 48..63 (records 8..10).
  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  if (cta < kOprojCtas) {
    if (tid < kQ * kMainRecords) {
      const int t = tid / kMainRecords, rec = tid - t * kMainRecords;
      oproj_publish_record(a, fold, epoch, cta, t, rec, kAttnRsRecElems * rec, nitems * 16);
    }
  } else if (tid < nitems * kQ * kHelperRecords) {
    const int item = tid / (kQ * kHelperRecords);
    const int rem = tid - item * (kQ * kHelperRecords);
    const int t = rem / kHelperRecords;
    const int rec_local = rem - t * kHelperRecords;
    oproj_publish_record(a, fold, epoch, oproj_chunk(cta, item), t, kMainRecords + rec_local,
                         item * 16 + kAttnRsRecElems * rec_local, item * 16 + 16);
  }
}

}  // namespace attn
}  // namespace m3
