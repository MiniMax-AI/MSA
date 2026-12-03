// Dense attention persistent mega-kernel (every rank): OP bodies. Q = 1 form: the Q = 8 geometry
// (kQCap = 8 token slots) is kept; token slot 0 is the live row (kQ = 1), slots 1..7 duplicate it
// (same x / residual / position) and are never published: the K / V cache rows, the public attn_out
// / residual_out / xq rows and the OWNER / GATHER roles exist for tok < kQ only. CTA roles (152
// CTAs x 384 threads, 8 consumer + 4 producer warps):
//   NORM   CTAs 72..135 (8 tok slots x 8 slices; slots >= kQ stage row 0)   z, residual_out,
//   Norm, xq -> arena kXqAttn (+ public xq, tok < kQ) PROJ   CTAs 0..147 (160 tiles x 7 K-pages)
//   Q (128 tiles) + K (16) + V (16) MXFP8 tiles, FP32 tile partials QKFIN  last-arrival PROJ
//   CTA per head-slot   Q: norm + RoPE + Q8 -> kQ8; K: norm + RoPE + K8 -> k_cache[P ..
//   P+kQ-1];
//                                                        V: E4M3(Vp) -> v_cache[P .. P+kQ-1] (pad
//                                                        slots: no cache store)
//   ATTN   CTAs 0..147 (kSplits whole-chunk key ranges)   all 64 (tok, head) rows x one
//   contiguous key range,
//                                                streamed as 64-key ring items (8 K + 8 V panels).
//                                                One body, op_attn_warp (attn_warp.cuh; mma.sync),
//                                                in two forms selected by the host from past
//                                                (ceil((past + 8) / 64) > kSplits * kRingSlots):
//                                                one item per score tile for shorter histories,
//                                                two items (one 128-key tile) for longer ones.
//                                                Both: online softmax with the running
//                                                maximum, P8 = E4M3(p), FP32 (O_s, m_s, l_s)
//   COMBINE CTAs 0..63 (one per head/dim-group) FP32 merge + Oq = Qmx(B(out)) for the one
//   live row
//                                                -> kOPayload / kOScales
//   OPROJ  consumers 0..147 + producer tails 148..151   448 tiles of 16 rows x 2048 K, FP32
//   fold, BF16 records OWNER  producer warps of CTAs 0..13 (kQ tok x 14 groups)   reduce-scatter
//   sum over 16 sources -> attn_out slice GATHER CTAs 112 / 120 / 136 / 144 (+ kQ - 1 each)
//   all-gather of the 15 remote slices of the live row(s)
// The PROJ / QKFIN / OPROJ / record machinery is that of the indexer-attention kernels; ATTN and
// COMBINE are the dense split / merge.
#pragma once
#include "m3_collective.cuh"
#include "m3_mma.cuh"
#include "m3_proj.cuh"
#include "m3_quant.cuh"
#include "m3_ring.cuh"

namespace m3 {
namespace attn {

// ---------------------------------------------------------------------------------------------------
// CTA sets
// ---------------------------------------------------------------------------------------------------
// Four independent heads each donate one three-item projection CTA to NORM.
// This leaves the longer four-item projection CTAs free to consume Xq promptly.
constexpr int kNormBase = 8;
constexpr int kNormStride = 16;
static_assert(kNormBase + kNormStride * (proj::kNormSlices - 1) < 64,
              "NORM owners are three-item CTAs in the first four Q heads");
constexpr int kCombineCtas =
    (kV / 32) * kHeadsPerRank; // one CTA per live head and MXFP8 dimension group
// One completion cohort covers one unchanged FP32 mini-merge.
constexpr int kSplitCohortSize = ((kSplits + 4 * kConsumerWarps - 1) / (4 * kConsumerWarps)) * 4;
constexpr int kSplitCohorts = (kSplits + kSplitCohortSize - 1) / kSplitCohortSize;
static_assert(arena::kSplitCohortCounters + size_t(kSplitCohorts) * arena::kCounterLine <=
                  arena::kOReadyHeadCounters,
              "aligned split counters fit reserved arena space");
__device__ __forceinline__ Counter split_cohort_counter(uint8_t *arena, int cohort) {
  return Counter{reinterpret_cast<uint32_t *>(arena + arena::kSplitCohortCounters +
                                              size_t(cohort) * arena::kCounterLine)};
}
// One coalesced record load per lane holds the head's complete operand,
// exact scale and epoch. The scalar b128 access observes them atomically.
struct OqOperand {
  uint32_t b0, b1, scale;
};
// The first record load can overlap independent weight-page acquisition.
// No operand is consumed until the complete scalar b128 snapshot has this epoch.
__device__ __forceinline__ OqOperand finish_operand(const void *address, uint32_t epoch,
                                                    uint64_t lo, uint64_t hi) {
  while (uint32_t(hi >> 32) != epoch) {
    __nanosleep(64);
    ld_rec(address, lo, hi);
  }
  return OqOperand{uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi)};
}
__device__ __forceinline__ OqOperand oq_load_head(const uint8_t *arena, uint32_t epoch, int head,
                                                  int lane) {
  OqOperand out;
  const size_t rec = size_t(head) * 32 + lane;
  wait_rec(arena + arena::kOPayload + rec * kRecBytes, epoch, out.b0, out.b1, out.scale);
  __syncwarp();
  return out;
}
__device__ __forceinline__ OqOperand oq_group(const OqOperand &head, int i, int lane) {
  const int src = 4 * i + (lane & 3);
  return OqOperand{__shfl_sync(0xffffffffu, head.b0, src), __shfl_sync(0xffffffffu, head.b1, src),
                   __shfl_sync(0xffffffffu, head.scale, src)};
}
// Caller completed the terminal consumer barrier. Each split, including an
// empty one, publishes once; every COMBINE reader acquires its covering cohorts.
__device__ __forceinline__ void publish_dense_split(uint8_t *arena, int cta, int tid) {
  split_cohort_counter(arena, cta / kSplitCohortSize).arrive(tid, true);
}
constexpr int kGatherBase = 120;
constexpr int kGather2Base = 144;
constexpr int kGather3Base = 112;
constexpr int kGather4Base = 136;
static_assert(kGatherBase + kQCap <= kGather4Base && kGather4Base + kQCap <= kGather2Base &&
                  kGather2Base + kQCap <= kGrid && kGather3Base + kQCap <= kGatherBase,
              "four disjoint gather cohorts fit the 152-CTA grid");

// ---------------------------------------------------------------------------------------------------
// PROJ over 148 CTAs, page p = tile * 7 + kslice (160 tiles: head-slot h owns tiles 16h..16h+15;
// h = 8 is the K head, h = 9 the V head). Head-slots 0..3 use 16 CTAs each (3 or 4 pair-items per
// CTA), slots 4..9 use 14 CTAs with 4 pair-items each. Every CTA publishes FP32 tile partials to
// arena kQkPart [tile][slot][tok][16] (slot 0 = the contributor owning the tile's kslice 0; each
// tile has 2 or 3 contributors) and adds one arrival on kCntHead + h.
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
// Equal-K pages from adjacent tiles are one ring item. Head-slots 0..3 split every seven-item tile
// pair across two CTAs; slots 4..9 use four items per CTA, so a pair has two or three contributors.
__device__ __forceinline__ int qk_tile_slots(int t) {
  const int h = t >> 4;
  if (h < 4)
    return 2;
  const int pair = (t & 15) >> 1;
  return (7 * pair + 6) / 4 - (7 * pair) / 4 + 1;
}
__device__ __forceinline__ uint32_t qk_head_arrivals(int h) { return h < 4 ? 16u : 14u; }

// Two non-contiguous 16-row pages with the same K slice fill one 0x8800 ring slot.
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
    const uint32_t slot = prod.ring.slot(prod.item);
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

// Capture every weight byte needed by a group before returning ring ownership.
struct QkWeightPair {
  uint4 a0, a1;
  uint32_t s0, s1;
};
__device__ __forceinline__ QkWeightPair qk_load_weight_pair(uint32_t page0_s, uint32_t page1_s,
                                                            int g, int lane, uint32_t s0,
                                                            uint32_t s1) {
  const uint32_t off = uint32_t(g) * kFragBytes + uint32_t(lane) * 16u;
  return QkWeightPair{lds_128(page0_s + off), lds_128(page1_s + off), s0, s1};
}
// Original per-group zero-C QMMA and ordered FP32 scaled accumulation.
__device__ __forceinline__ void qk_mx_step2(const QkWeightPair &w, uint2 bv, float sb,
                                            float (&run0)[4], float (&run1)[4]) {
  const float sa0_lo = __uint_as_float(w.s0 << 16), sa0_hi = __uint_as_float(w.s0 & 0xffff0000u);
  const float sa1_lo = __uint_as_float(w.s1 << 16), sa1_hi = __uint_as_float(w.s1 & 0xffff0000u);
  float d0[4], d1[4];
  qmma_zero(d0, w.a0, bv.x, bv.y);
  qmma_zero(d1, w.a1, bv.x, bv.y);
  mx_fma_pair(d0[0], d0[2], sa0_lo, sa0_hi, sb, run0[0], run0[2]);
  mx_fma_pair(d1[0], d1[2], sa1_lo, sa1_hi, sb, run1[0], run1[2]);
}

// Store only token zero in compact live-row warp planes.
__device__ __forceinline__ void qk_store_live(float *buf, int rows_per_cta, int warp, int tile,
                                              int lane, const float (&run)[4]) {
  if ((lane & 3) == 0) {
    float *dst = buf + size_t(warp) * kQ * rows_per_cta + tile * 16 + (lane >> 2);
    dst[0] = run[0];
    dst[8] = run[2];
  }
}

// Dual-tile CTAs retain both contiguous K partials until exit. Store both warp slabs into the
// 32-row fold layout, then publish them with one barrier pair.
__device__ __forceinline__ void qk_flush2(uint8_t *smem, uint8_t *arena, int tile0, int slot0,
                                          int tile1, int slot1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  qk_store_live(fold, 32, warp, 0, lane, run0);
  qk_store_live(fold, 32, warp, 1, lane, run1);
  consumer_sync();
  if (tid < kQ * 32) {
    const int tok = tid >> 5, row = tid & 31;
    const int tile = row < 16 ? tile0 : tile1;
    const int slot = row < 16 ? slot0 : slot1;
    float *dst =
        reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
    dst[tok * 16 + (row & 15)] = fold_partials(fold, 32, tok, row);
  }
  consumer_sync();
}

// A four-item CTA can straddle two adjacent tile pairs. Its first pair's warp slabs remain live in
// the otherwise-dead upper half of projection scratch while the second pair computes.
__device__ __forceinline__ void qk_flush4(uint8_t *smem, uint8_t *arena, int h, int lc, int pair0,
                                          int pair1, int tid, int lane, int warp,
                                          const float (&run0)[4], const float (&run1)[4]) {
  float *fold = reinterpret_cast<float *>(smem + proj::kFoldOff);
  qk_store_live(fold, 64, warp, 2, lane, run0);
  qk_store_live(fold, 64, warp, 3, lane, run1);
  consumer_sync();
  for (int i = tid; i < kQ * 64; i += kConsumerThreads) {
    const int tok = i >> 6, row = i & 63;
    const int pair = row < 32 ? pair0 : pair1;
    const int rel = row & 31;
    const int tile = 16 * h + 2 * pair + (rel >> 4);
    const int slot = qk_pair_slot(h, lc, pair);
    float *dst =
        reinterpret_cast<float *>(arena + arena::kQkPart) + (size_t(tile) * 3 + slot) * (kQ * 16);
    dst[tok * 16 + (rel & 15)] = fold_partials(fold, 64, tok, row);
  }
  consumer_sync();
}

// Arrive on this head-slot's completion counter and return the head id from the CTA that
// contributes the last partial of the epoch. The acquire part of the RMW observes the release
// sequence from every earlier contributor, so that CTA may consume all head partials without a
// second counter poll.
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

__device__ __forceinline__ int op_proj(const DenseArgs &a, Consumer &cons, uint8_t *smem,
                                       uint8_t *arena, uint32_t xq_bar, uint32_t epoch, int cta,
                                       int tid, int lane, int warp) {
  const int h = qk_head_of_cta(cta), lc = cta - qk_head_base(h);
  const int begin = qk_pair_begin(h, lc), end = qk_pair_end(h, lc);
  // Xq records are consumed directly from the generic global proxy. No
  // async copy reads Xq, and no staged payload/scale buffer is consumed.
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
      qk_store_live(fold, 64, warp, 0, lane, run0);
      qk_store_live(fold, 64, warp, 1, lane, run1);
      run0[0] = run0[1] = run0[2] = run0[3] = 0.f;
      run1[0] = run1[1] = run1[2] = run1[3] = 0.f;
      cur_pair = pair;
    }
    // Sixteen unique readers cover the four groups. Every later shuffle
    // names a lower-half source, so upper lanes need no duplicate polling.
    const int ag0 = (item - pair * kProjPages) * kQkGroups + warp * 4;
    const int rg = ag0 + ((lane >> 2) & 3);
    const void *xaddr = arena + arena::kXqAttn + (size_t(rg) * 4 + (lane & 3)) * kRecBytes;
    uint64_t xlo = 0, xhi = 0;
    if (lane < 16)
      ld_rec(xaddr, xlo, xhi);
    const uint32_t slot_s = cons.acquire(); // immutable weights, independent of Xq
    // Lossless setup packs each row-pair's quartet of scale words together.
    // Both vector reads remain inside this slot's acquired ownership interval.
    const uint32_t scale_s = slot_s + kScaleOff + uint32_t(warp) * 128u + uint32_t(lane >> 2) * 16u;
    const uint4 sw0 = lds_128(scale_s), sw1 = lds_128(scale_s + kQkPageBytes);
    QkWeightPair weights[4];
    weights[0] = qk_load_weight_pair(slot_s, slot_s + kQkPageBytes, warp * 4, lane, sw0.x, sw1.x);
    weights[1] =
        qk_load_weight_pair(slot_s, slot_s + kQkPageBytes, warp * 4 + 1, lane, sw0.y, sw1.y);
    weights[2] =
        qk_load_weight_pair(slot_s, slot_s + kQkPageBytes, warp * 4 + 2, lane, sw0.z, sw1.z);
    weights[3] =
        qk_load_weight_pair(slot_s, slot_s + kQkPageBytes, warp * 4 + 3, lane, sw0.w, sw1.w);
    // All weight payloads/scales are in private registers here. The
    // 256-consumer empty barrier permits refill only after every warp retires.
    cons.release(lane);
    OqOperand xrec{};
    if (lane < 16)
      xrec = finish_operand(xaddr, epoch, xlo, xhi);
    __syncwarp();
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const OqOperand b = oq_group(xrec, g4, lane);
      qk_mx_step2(weights[g4], make_uint2(b.b0, b.b1), __uint_as_float(b.scale), run0, run1);
    }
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
// QKFIN on each head-slot's last-arriving PROJ CTA: fold the head's 16 tiles in K order, BF16
// round, then Q (h < 8): torch-order norm statistics, norm / RoPE / E4M3 -> arena kQ8 (m16n8k32
// A-fragment image, tile tok >> 1, row (tok & 1) * 8 + h); K (h == 8): norm / RoPE / E4M3 ->
// k_cache[P + tok]; V (h == 9): E4M3(Vp) -> v_cache[P + tok] (no norm, no RoPE).
// Gamma and the 8 tokens' rope rows are prefetched into smem.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kQfRowsOff = proj::kFoldOff + kConsumerWarps * kQ * 16 * 4;
constexpr uint32_t kQfRopeOff = kQfRowsOff + kQ * kD * 2;  // [33920,34176)
constexpr uint32_t kQfGammaOff = kQfRopeOff + kQ * kR * 4; // [34176,34688)
static_assert(kQfGammaOff + kD * 2 <= kOpScratchBytes, "qkfin scratch fits");
static_assert(proj::kFoldOff + kConsumerWarps * kQ * 64 * 4 <= coll::kOwnerPrefetchOff,
              "all projection folds are disjoint from early OWNER");
static_assert(kQfGammaOff + kD * 2 <= coll::kOwnerPrefetchOff,
              "QKFIN staging is disjoint from early OWNER");

// Q=1 uses torch's 64-lane D=256 reduction for both Q and K. Compute each
// owner's two float4 partials before exchanging them; this preserves every
// RN operation while avoiding the eight raw-word shuffles of the padded path.
__device__ __forceinline__ float qk_torch_mean(uint4 raw, int lane) {
  static_assert(kQ == 1 && torch_reduce_bw(kQ * kHeadsPerRank, kD) == 64 &&
                    torch_reduce_bw(kQ, kD) == 64,
                "single-row Q/K statistic layout");
  const float av[4] = {bf16_lo(raw.x), bf16_hi(raw.x), bf16_lo(raw.y), bf16_hi(raw.y)};
  const float bv[4] = {bf16_lo(raw.z), bf16_hi(raw.z), bf16_lo(raw.w), bf16_hi(raw.w)};
  float as[4], bs[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    as[i] = __fadd_rn(0.f, __fmul_rn(av[i], av[i]));
    bs[i] = __fadd_rn(0.f, __fmul_rn(bv[i], bv[i]));
  }
  const float x = __fadd_rn(__fadd_rn(__fadd_rn(as[0], as[1]), as[2]), as[3]);
  const float y = __fadd_rn(__fadd_rn(__fadd_rn(bs[0], bs[1]), bs[2]), bs[3]);
  const bool upper = (lane & 16) != 0;
  const float keep = upper ? y : x, send = upper ? x : y;
  const float other = __shfl_xor_sync(0xffffffffu, send, 16);
  // Packed lower lanes hold the even torch lanes, upper lanes the odd ones.
  // Preserve low-owner + high-owner order, then restore torch's lane order.
  const float packed = upper ? __fadd_rn(other, keep) : __fadd_rn(keep, other);
  const float val = __shfl_sync(0xffffffffu, packed, (lane >> 1) | ((lane & 1) << 4));
  return torch_tree_mean<kD>(val, lane);
}

__device__ __forceinline__ void op_qkfin(const DenseArgs &a, uint8_t *smem, uint8_t *arena, int cta,
                                         int h, int tid, int lane, int warp) {
  const bool is_k = (h == kKHead), is_v = (h == kVHead);
  // Only warp zero consumes Q/K metadata. Keep each lane's gamma and
  // rotary vectors in registers, loaded before the independent head fold.
  uint4 gamma_words;
  float rope_cos[8], rope_sin[8];
  if (warp == 0 && !is_v) {
    const __nv_bfloat16 *gamma = is_k ? a.k_gamma : a.q_gamma;
    gamma_words = reinterpret_cast<const uint4 *>(gamma)[lane];
    if (lane < 8) {
      const float *row = a.rope + a.positions[0] * kR + (lane & 3) * 8;
      const float4 c0 = reinterpret_cast<const float4 *>(row)[0];
      const float4 c1 = reinterpret_cast<const float4 *>(row)[1];
      const float4 s0 = reinterpret_cast<const float4 *>(row + 32)[0];
      const float4 s1 = reinterpret_cast<const float4 *>(row + 32)[1];
      rope_cos[0] = c0.x;
      rope_cos[1] = c0.y;
      rope_cos[2] = c0.z;
      rope_cos[3] = c0.w;
      rope_cos[4] = c1.x;
      rope_cos[5] = c1.y;
      rope_cos[6] = c1.z;
      rope_cos[7] = c1.w;
      rope_sin[0] = s0.x;
      rope_sin[1] = s0.y;
      rope_sin[2] = s0.z;
      rope_sin[3] = s0.w;
      rope_sin[4] = s1.x;
      rope_sin[5] = s1.y;
      rope_sin[6] = s1.z;
      rope_sin[7] = s1.w;
    }
  }
  // qk_arrive_last already propagated the head acquire to all consumers.
  // Metadata writers and readers belong to warp zero; retain the terminal
  // consumer barrier to retire its readers and publish Q8/K8/V8 globally.
  if (warp == 0)
    __syncwarp();
  // The only live projection row is finalized by warp zero.
  if (warp < kQ) {
    // thread -> (tok = warp, dims d = lane*8 .. +8): fold the 2..3 tile partials in K order,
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
    if (is_v) {
      // V8 = E4M3(Vp): the BF16 projection value straight to the public cache row (no norm, no
      // RoPE, v_scale = 1.0).
      const uint32_t vlo = e4m3x2_from_f32(bf16_lo(raw.x), bf16_hi(raw.x)) |
                           (e4m3x2_from_f32(bf16_lo(raw.y), bf16_hi(raw.y)) << 16);
      const uint32_t vhi = e4m3x2_from_f32(bf16_lo(raw.z), bf16_hi(raw.z)) |
                           (e4m3x2_from_f32(bf16_lo(raw.w), bf16_hi(raw.w)) << 16);
      if (tok < kQ) { // public V8 row of the live token only (pad slots are never stored: rows
                      // outside [P, P+kQ) stay bit-exact)
        uint8_t *row_c = a.v_cache + (size_t(past_of(a)) + tok) * kV + lane * 8;
        *reinterpret_cast<uint2 *>(row_c) = make_uint2(vlo, vhi);
      }
    } else {
      static_assert(torch_reduce_bw(kQ * kHeadsPerRank, kD) == 64 && torch_reduce_bw(kQ, kD) == 64,
                    "qk norm layouts (Q = 1: the reference reduces q as [1,8,256] and k as "
                    "[1,1,256]: 64-lane rows for both)");
      const float mean = qk_torch_mean(raw, lane);
      const float rs = gemma_rs_mean(mean, kRmsNormEps); // eps = rms_norm_eps
      float v[8], n[8];
      {
        const uint4 gg = gamma_words;
        const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float n0 = __fmul_rn(__fmul_rn(bf16_lo(rw[j]), rs), __fadd_rn(1.f, bf16_lo(gw[j])));
          const float n1 = __fmul_rn(__fmul_rn(bf16_hi(rw[j]), rs), __fadd_rn(1.f, bf16_hi(gw[j])));
          const uint32_t np = pack_bf16x2(n0, n1); // two exact BF16 boundaries, one instruction
          n[2 * j] = bf16_lo(np);
          n[2 * j + 1] = bf16_hi(np);
        }
      }
      // RoPE on dims [0,32) paired with [32,64): lanes 0..3 hold a (dims 0..31), lanes 4..7 hold b
      // (32..63).
      if (lane < 8) {
        const bool lo = lane < 4;
        const int partner = lo ? lane + 4 : lane - 4;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const float other0 = __shfl_sync(0x000000ffu, n[i], partner, 8);
          const float other1 = __shfl_sync(0x000000ffu, n[i + 1], partner, 8);
          const float c0 = rope_cos[i], s0 = rope_sin[i];
          const float c1 = rope_cos[i + 1], s1 = rope_sin[i + 1];
          const float ac0 = __fmul_rn(n[i], c0), bs0 = __fmul_rn(other0, s0);
          const float ac1 = __fmul_rn(n[i + 1], c1), bs1 = __fmul_rn(other1, s1);
          const float r0 = lo ? __fsub_rn(ac0, bs0) : __fadd_rn(bs0, ac0);
          const float r1 = lo ? __fsub_rn(ac1, bs1) : __fadd_rn(bs1, ac1);
          const uint32_t rp = pack_bf16x2(r0, r1); // retain the separate RoPE BF16 boundaries
          v[i] = bf16_lo(rp);
          v[i + 1] = bf16_hi(rp);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[i] = n[i];
      }
      // Q8 = E4M3(Qr), K8 = E4M3(Kr) straight from the BF16 rotated values (unit
      // scales, no division).
      const uint32_t qlo = e4m3x2_from_f32(v[0], v[1]) | (e4m3x2_from_f32(v[2], v[3]) << 16);
      const uint32_t qhi = e4m3x2_from_f32(v[4], v[5]) | (e4m3x2_from_f32(v[6], v[7]) << 16);
      if (is_k) {
        // public cache row P + tok, dims lane*8.. (live token only; pad slots are never stored)
        if (tok < kQ) {
          uint8_t *row_c = a.k_cache + (size_t(past_of(a)) + tok) * kD + lane * 8;
          *reinterpret_cast<uint2 *>(row_c) = make_uint2(qlo, qhi);
        }
      } else {
        // Dense Q8 B fragments: [K group][head][four uint2 lane operands].
        // Pair dims d..d+3 with d+16..d+19 for a coalesced 64-bit consumer load.
        static_assert(kQ == 1, "compact query operand is the single live row");
        uint32_t *q = reinterpret_cast<uint32_t *>(arena + arena::kQ8) +
                      ((lane >> 2) * kHeadsPerRank + h) * 8;
        const int word = (lane & 1) * 4 + ((lane >> 1) & 1);
        q[word] = qlo;
        q[word + 2] = qhi;
      }
    }
  }
  consumer_sync();
  // The K / V heads' ordinary global cache stores feed ATTN cp.async.bulk panel reads. Publish
  // those generic-proxy writes to the async proxy before the release counter; the aggregate
  // QK-ready acquire then carries this ordering to every panel issuer.
  if ((is_k || is_v) && tid == 0)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  Counter::at(arena, kCntQkReady).arrive(tid, true);
}

// ---------------------------------------------------------------------------------------------------
// ATTN: split schedule. n = past + kQ keys live in nb = ceil(n / 8) blocks of 8 consecutive cache
// rows; split s of the kSplits CTAs owns blocks [nb s / kSplits, nb (s+1) / kSplits) and streams
// them in chunks of 8 blocks (64 keys, one ring item of 8 K panels + 8 V panels). Chunk slot (nt,
// n) (QK N-tile nt = 0..7, column n = 0..7) lives in panel (n + 4 (nt & 1)) & 7, row nt and is key
// 8 (blk0 + panel) + nt. Panels of blocks beyond the split's end copy the last valid block (finite
// bytes, masked by P8 = 0); rows beyond past + 7 are clamped to past + 7.
// ---------------------------------------------------------------------------------------------------
struct SplitRange {
  int blk_begin, blk_end;
};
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
  if (s >= ns)
    return SplitRange{nb, nb};
  // For one-chunk live splits the quotient is exactly s. Otherwise its
  // denominator is the compile-time CTA count, with wide products.
  const int c0 = nc <= kSplits ? s : int((int64_t(nc) * s) / kSplits);
  const int c1 = nc <= kSplits ? s + 1 : int((int64_t(nc) * (s + 1)) / kSplits);
  return SplitRange{kKvPanels * c0, min(nb, kKvPanels * c1)};
}
// The short body is selected only for nc <= kSplits * kRingSlots, so these 32-bit products are
// bounded.
__device__ __forceinline__ SplitRange split_range_short(int past, int s) {
  const int nb = (past + kQ + kKvBlock - 1) / kKvBlock;
  const int nc = (nb + kKvPanels - 1) / kKvPanels;
  const int ns = min(kSplits, nc);
  if (s >= ns)
    return SplitRange{nb, nb};
  const int c0 = (nc * s) / ns, c1 = (nc * (s + 1)) / ns;
  return SplitRange{kKvPanels * c0, min(nb, kKvPanels * c1)};
}
__device__ __forceinline__ int split_chunks(const SplitRange &r) {
  return (r.blk_end - r.blk_begin + kKvPanels - 1) / kKvPanels;
}

// Live register-MMA attention needs only P8 and two 8x8 statistics arrays.
// Entry barrier 4 retires all PROJ/QKFIN readers before these bytes are reused.
constexpr uint32_t kAP8XOff = 8 * 1024;            // [8192,9216), uint32 [8][32]
constexpr uint32_t kARowMaxOff = kAP8XOff + 1024;  // [9216,9472), float [8][8]
constexpr uint32_t kALPartOff = kARowMaxOff + 256; // [9472,9728), float [8][8]
static_assert(kALPartOff + 256 <= coll::kOwnerPrefetchOff,
              "live attention scratch is disjoint from early OWNER");

// Producer warps of an ATTN CTA: stream the split's chunks. Chunks whose keys are all history (<
// past) do not depend on QKFIN; up to kRingSlots of them are issued before the qk_ready acquire
// (the consumers release no item before they have Q8, so a fifth item would deadlock). Warp 0 lane
// 0 then spins on kCntQkReady and the acquire is handed to the consumers through barrier 4 (they
// stage the Q8 image after it).
__device__ __forceinline__ int oproj_items(int cta);
__device__ __forceinline__ int oproj_chunk(int cta, int item);
__device__ __forceinline__ int oproj_tile(int cta, int item);

// Hint this CTA's immutable output pages once, using the same ownership map
// as its later demand copies. Producer warp one can issue the hints while
// warp zero continues the independent K/V or weight-copy stream.
__device__ __forceinline__ void hint_oproj_pages(const DenseArgs &a, int cta, int ptid) {
  const int item = ptid - 32;
  if (item >= 0 && item < oproj_items(cta)) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prefetch_l2_bulk(a.wo_pages + size_t(page) * kOprojPageBytes, kOprojPageBytes);
  }
}

template <bool WideRange = false>
__device__ __forceinline__ void produce_attn(const DenseArgs &a, Producer &prod, uint8_t *arena,
                                             uint32_t epoch, int cta) {
  const int past = past_of(a);
  const SplitRange r = WideRange ? split_range(past, cta) : split_range_short(past, cta);
  const int nchunks = split_chunks(r);
  const int ptid = prod.ptid;
  const int max_row = past + (kQ - 1); // rows beyond the live append are clamped and masked
  uint32_t stream_slot = 0, stream_phase = 0;
  if constexpr (WideRange) {
    stream_slot = prod.ring.slot(prod.item);
    stream_phase = prod.ring.phase(prod.item);
  }
  const int panel_id = WideRange ? 4 * (ptid >> 5) + (ptid & 31) : ptid;
  const bool panel_issuer = WideRange ? (ptid & 31) < 4 : ptid < 2 * kKvPanels;
  const int panel = panel_id & 7;
  const uint8_t *cache = panel_id >= kKvPanels ? a.v_cache : a.k_cache;
  const uint32_t panel_off =
      (panel_id >= kKvPanels ? kKvVOff : 0u) + uint32_t(panel) * kKvPanelStride;
  bool handed = false;
  const auto handoff = [&]() {
    if (ptid == 0)
      Counter::at(arena, kCntQkReady).spin(uint32_t(kProjHeads) * epoch);
    producer_sync(); // acquire visible to all producers
    asm volatile("barrier.cta.arrive 4, %0;" ::"n"(kBlock)
                 : "memory"); // consumers may stage Q8 (bar.sync 4)
    handed = true;
    // Defer the output stream until all input projections have finished.
    hint_oproj_pages(a, cta, ptid);
  };
#pragma unroll 1
  for (int j = 0; j < nchunks; ++j) {
    const int blk_last =
        min(r.blk_begin + kKvPanels * (j + 1), r.blk_end) - 1; // last valid block of the chunk
    const int valid_panels = blk_last - (r.blk_begin + kKvPanels * j) + 1;
    const bool needs_current =
        WideRange ? (int64_t(blk_last) + 1) * kKvBlock > int64_t(past)
                  : (blk_last + 1) * kKvBlock > past; // some key >= past: QKFIN rows
    if (!handed && (j >= int(prod.ring.depth()) || needs_current))
      handoff();
    const uint32_t item = prod.item;
    const uint32_t slot = WideRange ? stream_slot : prod.ring.slot(item);
    const uint32_t full = prod.ring.full_s + slot * 8;
    const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
    if constexpr (WideRange)
      mbar_wait(prod.ring.empty_s + slot * 8, stream_phase ^ 1u);
    else
      prod.wait_empty();
    if constexpr (WideRange) {
      if ((ptid & 31) == 0) {
        // Warps 0/2 own panels 0..3 of K/V; warps 1/3 own panels 4..7.
        const int warp_panels = max(0, min(4, valid_panels - 4 * ((ptid >> 5) & 1)));
        if (warp_panels)
          mbar_arrive_expect_tx(full, uint32_t(warp_panels) * kKvPanelBytes);
        else
          mbar_arrive(full);
      }
      __syncwarp(); // publish this warp's transaction expectation before issue
    } else {
      if (ptid == 0)
        mbar_arrive_expect_tx(full, uint32_t(2 * valid_panels) * kKvPanelBytes);
      else if ((ptid & 31) == 0)
        mbar_arrive(full);
    }
    if (panel_issuer && panel < valid_panels) {
      int blk = r.blk_begin + kKvPanels * j + panel;
      if (blk > blk_last)
        blk = blk_last; // beyond the range: finite duplicate bytes (masked)
      const uint32_t dst = dst0 + panel_off;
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
    if constexpr (WideRange) {
      if (++stream_slot == uint32_t(kRingSlots)) {
        stream_slot = 0;
        stream_phase ^= 1u;
      }
    }
  }
  if (!handed)
    handoff(); // consumers always wait on barrier 4 (also for a split without chunks)
}

#include "attn_warp.cuh"

// Every entry image runs the attention body op_attn_warp<1/2> (attn_warp.cuh).

// ---------------------------------------------------------------------------------------------------
// Merge + COMBINE on CTAs 0..63: head = cta >> 3, dimension group = cta & 7. Flash-decoding
// merge of the kSplits FP32 partials: M = max_s m_s, w_s = 2^(m_s - M) (0 for a dead split), L =
// sum_s w_s l_s, out[d] = (sum_s w_s O_s[d]) / L (FP32 fma chain in split order, one IEEE
// division), attention = B(out); then Each CTA owns one 32-dim group of one head; Oq =
// Qmx(B(attention)) -> token 0 of kOPayload [group][tok][32] in the OPROJ B-fragment byte order,
// kOScales [group][tok].
// ---------------------------------------------------------------------------------------------------
constexpr int kCStoredSplits = 160;
constexpr uint32_t kCWOff = 0;                              // f32 w_s [kSplits]
constexpr uint32_t kCWLOff = kCWOff + kCStoredSplits * 4;   // f32 w_s * l_s [kSplits]
constexpr uint32_t kCRedOff = kCWLOff + kCStoredSplits * 4; // f32 [8] warp maxima
constexpr uint32_t kCLPartOff = 1408;                       // f32 [8] warp denominator subtotals
constexpr int kCombineGroups = kConsumerThreads / 8; // 32 independent eight-lane split groups
constexpr int kCombineDims = 32;
constexpr int kCombineWarpSplits = ((kSplits + 4 * kConsumerWarps - 1) / (4 * kConsumerWarps)) * 4;
static_assert(kCombineWarpSplits == kSplitCohortSize, "one acquire covers one mini-merge");
static_assert(kCombineWarpSplits <= 32 && kCombineWarpSplits * kConsumerWarps >= kSplits,
              "one statistic per lane covers every split in contiguous warp intervals");
constexpr uint32_t kCFoldOff = 2048; // f32 [8 warp][32 dim] numerator subtotals
static_assert(kCFoldOff + kConsumerWarps * kCombineDims * 4 <= kOpScratchBytes,
              "parallel COMBINE fold fits op scratch");
static_assert(kCFoldOff + kConsumerWarps * kCombineDims * 4 <= coll::kOwnerPrefetchOff,
              "COMBINE scratch is disjoint from early OWNER");
static_assert(kSplits <= kCStoredSplits && kSplits <= kConsumerThreads,
              "COMBINE: one thread per split");

__device__ __forceinline__ void op_combine(const DenseArgs &a, uint8_t *smem, uint8_t *arena,
                                           uint32_t epoch, int cta, int tid, int lane, int warp) {
  const int head = cta >> 3, dim_group = cta & 7;
  const int row = head; // Q=1: each CTA merges a disjoint 32-dimension group of the live row.
  const int begin = warp * kCombineWarpSplits;
  const int end = min(begin + kCombineWarpSplits, kSplits);
  // Each warp acquires only the cohorts covering its disjoint split interval.
  // Lane 0's acquire fences precede the warp-wide handoff to every reader.
  if (lane == 0 && begin < end) {
    for (int cohort = begin / kSplitCohortSize; cohort <= (end - 1) / kSplitCohortSize; ++cohort) {
      const int count = min(kSplitCohortSize, kSplits - cohort * kSplitCohortSize);
      split_cohort_counter(arena, cohort).spin(uint32_t(count) * epoch);
    }
  }
  __syncwarp();
  float *red = reinterpret_cast<float *>(smem + kCRedOff);
  float *lpart = reinterpret_cast<float *>(smem + kCLPartOff);
  // Each warp owns a complete FP32 mini-merge over its contiguous split interval.
  // Local normalization removes the shared global-max and weight exchanges.
  const int split = begin + lane;
  float m = -INFINITY, l = 0.f;
  if (lane < kCombineWarpSplits && split < end) {
    const float2 st = *reinterpret_cast<const float2 *>(arena + arena::stats_off(split, row));
    m = st.x;
    l = st.y;
  }
  const int group = lane >> 3, glane = lane & 7;
  const int chunks = int((int64_t(past_of(a)) + kQ + kChunkKeys - 1) / kChunkKeys);
  const int live_splits = min(kSplits, chunks);
  float4 partial[kCombineWarpSplits / 4];
#pragma unroll
  for (int i = 0; i < kCombineWarpSplits / 4; ++i) {
    const int s = begin + group + 4 * i;
    partial[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (s < end && s < live_splits) {
      const float4 *src =
          reinterpret_cast<const float4 *>(arena + arena::part_group_off(s, row, dim_group)) +
          glane;
      // Start all independent payload reads before the statistic reductions.
      asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(partial[i].x), "=f"(partial[i].y), "=f"(partial[i].z), "=f"(partial[i].w)
                   : "l"(src)
                   : "memory");
    }
  }
  const float wm = warp_max(m);
  const float w = m != -INFINITY ? softmax_exp2(__fsub_rn(m, wm)) : 0.f;
  const float lp = warp_sum(__fmul_rn(w, l));
  if (lane == 0) {
    red[warp] = wm;
    lpart[warp] = lp;
  }

  float4 subtotal = {};
#pragma unroll
  for (int i = 0; i < kCombineWarpSplits / 4; ++i) {
    const int j = group + 4 * i;
    // Every lane executes every shuffle, including the final incomplete stripe.
    const float ws = __shfl_sync(0xffffffffu, w, j);
    if (ws != 0.f) {
      const float4 v4 = partial[i];
      subtotal.x = fmaf(ws, v4.x, subtotal.x);
      subtotal.y = fmaf(ws, v4.y, subtotal.y);
      subtotal.z = fmaf(ws, v4.z, subtotal.z);
      subtotal.w = fmaf(ws, v4.w, subtotal.w);
    }
  }
  // Four split subgroups in a warp own the same dimensions. Fold them in registers
  // before publishing eight disjoint warp planes to the finalizing warp.
#pragma unroll
  for (int distance = 16; distance >= 8; distance >>= 1) {
    subtotal.x = __fadd_rn(subtotal.x, __shfl_xor_sync(0xffffffffu, subtotal.x, distance));
    subtotal.y = __fadd_rn(subtotal.y, __shfl_xor_sync(0xffffffffu, subtotal.y, distance));
    subtotal.z = __fadd_rn(subtotal.z, __shfl_xor_sync(0xffffffffu, subtotal.z, distance));
    subtotal.w = __fadd_rn(subtotal.w, __shfl_xor_sync(0xffffffffu, subtotal.w, distance));
  }
  float *fold = reinterpret_cast<float *>(smem + kCFoldOff);
  if (lane < 8)
    *reinterpret_cast<float4 *>(fold + warp * kCombineDims + 4 * glane) = subtotal;
  consumer_sync(); // all mini-merge statistics and numerators are now complete

  if (warp == 0) {
    // One lane per mini-merge computes its rescale and denominator contribution;
    // the warp broadcasts each weight to the existing eight-way FP32 numerator fold.
    const float mw = lane < kConsumerWarps ? red[lane] : -INFINITY;
    const float M = warp_max(mw);
    const float weight = mw != -INFINITY ? softmax_exp2(__fsub_rn(mw, M)) : 0.f;
    const float dl = lane < kConsumerWarps ? __fmul_rn(weight, lpart[lane]) : 0.f;
    const float L = warp_sum(dl);
    float acc = 0.f;
    // Restore canonical dimension lanes from the register-native partial layout.
    const int fold_dim = (lane & 7) * 4 + (lane >> 3);
#pragma unroll
    for (int wpart = 0; wpart < kConsumerWarps; ++wpart) {
      const float scale = __shfl_sync(0xffffffffu, weight, wpart);
      acc = fmaf(scale, fold[wpart * kCombineDims + fold_dim], acc);
    }
    const float outv = (L > 0.f) ? __fdiv_rn(acc, L) : 0.f;
    const float v = round_bf16(outv);      // attention output = B(out), then Qmx
    const float amax = warp_max(fabsf(v)); // one live MXFP8 group per CTA
    const int e = mx_exponent_bf16_value(amax);
    const uint32_t pb =
        e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e); // zero-group flush
    const int gg = head * (kV / 32) + dim_group;
    // Four unique writers each own a complete 16-byte operand/scale/epoch record.
    const uint32_t packed = pb | (__shfl_down_sync(0xffffffffu, pb, 1) << 8) |
                            (__shfl_down_sync(0xffffffffu, pb, 2) << 16) |
                            (__shfl_down_sync(0xffffffffu, pb, 3) << 24);
    const uint32_t b0 = __shfl_sync(0xffffffffu, packed, 4 * (lane & 3));
    const uint32_t b1 = __shfl_sync(0xffffffffu, packed, 16 + 4 * (lane & 3));
    const uint32_t sbits = __float_as_uint(ue8m0_to_f32(mx_scale_byte(e)));
    if (lane < 4)
      st_rec(arena + arena::kOPayload + (size_t(gg) * 4 + lane) * kRecBytes, b0, b1, sbits, epoch);
  }
  consumer_sync();
}

// ---------------------------------------------------------------------------------------------------
// OPROJ: 448 independent 16-row Wo tiles (page = 16 output rows x 2048 K = 64 groups). Main CTAs
// 0..111 compute tiles 0..2 of their own 64-row chunk; helpers 112..143 compute tile 3 of chunks 3
// helper .. + 2; helpers 144..147 the first three chunks of their four-chunk groups (96..98,
// 100..102, 104..106, 108..110); the producer-only CTAs 148..151 compute tile 3 of chunks 99, 103,
// 107, 111. Records: rows 0..47 (tiles 0..2) = records 0..7 of the main; rows 48..63 (tile 3) =
// records 8..10. BF16 rounding only after the complete local FP32 fold (Tb_r = B(T_r)).
// ---------------------------------------------------------------------------------------------------
constexpr int kOprojHelperCtas = 36; // consumer helpers 112..147, three pages each
constexpr int kOprojEnd = kOprojCtas + kOprojHelperCtas; // 148: consumers stop here
constexpr int kOprojProdTailBase = kOprojEnd; // 148: producer-only one-page CTAs 148..151
constexpr int kOprojProdEnd = kGrid;          // 152
constexpr int kOprojProdRegularHelpers = kOprojHelperCtas - 4; // 32: contiguous three-page helpers
constexpr int kOprojProdStridedHelpers = kOprojHelperCtas - kOprojProdRegularHelpers; // 4
static_assert(3 * kOprojProdRegularHelpers + 4 * kOprojProdStridedHelpers == kOprojCtas &&
                  kOprojProdEnd - kOprojProdTailBase == kOprojProdStridedHelpers,
              "tile-3 chunks 0..111 covered exactly once");
constexpr int kOprojGroupsPerWarp = kOprojGroups / kConsumerWarps; // 8
constexpr int kOprojFoldPitch = 68; // bank-clean padded token pitch (64 rows + 4)
constexpr uint32_t kOFoldOff = 0;   // f32 [8 warps][1 tok][68] = 2176 B
static_assert(kOFoldOff + kConsumerWarps * kQ * kOprojFoldPitch * 4 <= kOpScratchBytes,
              "oproj scratch fits");
static_assert(kOFoldOff + kConsumerWarps * kQ * kOprojFoldPitch * 4 <= coll::kOwnerPrefetchOff,
              "consumer OPROJ fold and the producer owner slab are disjoint");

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

__device__ __forceinline__ void produce_oproj_pages(const DenseArgs &a, Producer &prod, int cta) {
#pragma unroll 1
  for (int item = 0; item < oproj_items(cta); ++item) {
    const int page = oproj_chunk(cta, item) * kOprojTilesPerCta + oproj_tile(cta, item);
    prod.page(a.wo_pages + size_t(page) * kOprojPageBytes, kOprojPageBytes);
  }
}

// Q=1 OPROJ: broadcast the live B column through the required n8 MMA shape.
// Retain only the two even-column accumulators; lane&3 == 0 owns token 0.
__device__ __forceinline__ void oproj_step_operand(uint32_t page_s, uint32_t scale_off, uint2 bv,
                                                   float sb, int g, int lane, float (&run)[2]) {
  const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
  const uint32_t sw =
      lds_u32(page_s + scale_off + uint32_t(g) * kTileScaleBytes + uint32_t(lane >> 2) * 4u);
  const float sa_lo = __uint_as_float(sw << 16), sa_hi = __uint_as_float(sw & 0xffff0000u);
  float d[4];
  qmma_zero(d, aw, bv.x, bv.y);
  mx_fma_pair(d[0], d[2], sa_lo, sa_hi, sb, run[0], run[1]);
}

// Compact fold layout: eight live-row warp slabs, retaining the 68-float pitch.
__device__ __forceinline__ void oproj_store_live(float *fold, int warp, int tile, int lane,
                                                 const float (&run)[2]) {
  static_assert(kQ == 1, "live-column OPROJ requires Q=1");
  if ((lane & 3) == 0) {
    float *dst = fold + size_t(warp) * kQ * kOprojFoldPitch + tile * 16 + (lane >> 2);
    dst[0] = run[0];
    dst[8] = run[1];
  }
}

// One lane folds one live dimension in the unchanged 0..7 warp order.
// Whole warps assemble up to four six-value records entirely in registers.
__device__ __forceinline__ void oproj_publish_rows(const DenseArgs &a, const float *fold,
                                                   uint32_t epoch, int chunk, int row_base,
                                                   int live_rows, int first_rec, int records,
                                                   int lane) {
  static_assert(kQ == 1 && kAttnRsRecElems == 6, "live-row wire fold");
  float sum = 0.f;
  uint32_t fw_s = smem_u32(fold + row_base + lane);
  constexpr uint32_t kFoldWarpStride = kQ * kOprojFoldPitch * sizeof(float);
  if (lane < live_rows) {
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      sum = __fadd_rn(sum, __uint_as_float(lds_u32(fw_s)));
      fw_s += kFoldWarpStride;
    }
  }
  const int rec = lane & 3;
  const float v0 = __shfl_sync(0xffffffffu, sum, rec * 6);
  const float v1 = __shfl_sync(0xffffffffu, sum, rec * 6 + 1);
  const float v2 = __shfl_sync(0xffffffffu, sum, rec * 6 + 2);
  const float v3 = __shfl_sync(0xffffffffu, sum, rec * 6 + 3);
  const float v4 = __shfl_sync(0xffffffffu, sum, rec * 6 + 4);
  const float v5 = __shfl_sync(0xffffffffu, sum, rec * 6 + 5);
  const int owner = chunk / 7, cprime = chunk - owner * 7;
  if (lane < records)
    st_rec(a.peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, 0, first_rec + rec),
           pack_bf16x2(v0, v1), pack_bf16x2(v2, v3), pack_bf16x2(v4, v5), epoch);
}

// Production CTAs 148..151 each own one tile-3 page, computed on their four producer warps (their
// consumer warps have no OPROJ role). Producer warp p accumulates the logical consumer warps p and
// p + 4 (groups 8 w .. 8 w + 7 each) as two independent FP32 chains and stores them into
// rows 48..63 of the eight fold slabs; the records then use the same eight-way fold order as the
// consumer path.
__device__ __forceinline__ void produce_oproj_tail4(const DenseArgs &a, Producer &prod,
                                                    uint8_t *smem, uint8_t *arena, uint32_t epoch,
                                                    int cta, int ptid) {
  static_assert(2 * kProducerWarps == kHeadsPerRank && kOprojGroupsPerWarp == kV / 32,
                "each producer-tail warp contracts exactly its two acquired heads");
  const int lane = ptid & 31, pwarp = ptid >> 5;
  const uint32_t item = prod.item - 1u; // the dedicated tail page is this CTA's final item
  const uint32_t slot = prod.ring.slot(item);
  mbar_wait(prod.ring.full_s + slot * 8u, prod.ring.phase(item));
  const uint32_t page_s = prod.ring.ring_s + slot * kRingSlotBytes;

  const OqOperand oq0 = oq_load_head(arena, epoch, pwarp, lane);
  const OqOperand oq1 = oq_load_head(arena, epoch, pwarp + kProducerWarps, lane);
  constexpr uint32_t scale_off = page_scale_off(1, kOprojGroups);
  const int w0 = pwarp, w1 = pwarp + kProducerWarps;
  float run0[2] = {0.f, 0.f};
  float run1[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kOprojGroupsPerWarp; ++i) {
    const OqOperand b0 = oq_group(oq0, i, lane), b1 = oq_group(oq1, i, lane);
    oproj_step_operand(page_s, scale_off, make_uint2(b0.b0, b0.b1), __uint_as_float(b0.scale),
                       w0 * kOprojGroupsPerWarp + i, lane, run0);
    oproj_step_operand(page_s, scale_off, make_uint2(b1.b0, b1.b1), __uint_as_float(b1.scale),
                       w1 * kOprojGroupsPerWarp + i, lane, run1);
  }
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);
  oproj_store_live(fold, w0, 3, lane, run0);
  oproj_store_live(fold, w1, 3, lane, run1);
  producer_sync(); // publish all eight logical fold planes
  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  if (pwarp == 0)
    oproj_publish_rows(a, fold, epoch, oproj_chunk(cta, 0), 48, 16, kMainRecords, kHelperRecords,
                       lane);
}

__device__ __forceinline__ void op_oproj(const DenseArgs &a, Consumer &cons, uint8_t *smem,
                                         uint8_t *arena, uint32_t epoch, int cta, int tid, int lane,
                                         int warp) {
  constexpr int nitems = 3;
  static_assert(nitems <= 4, "terminal pages fit both ring depths without reuse");
  static_assert(kOprojGroupsPerWarp == kV / 32 && kConsumerWarps == kHeadsPerRank,
                "one consumer warp contracts one complete head");
  const void *oaddr = arena + arena::kOPayload + (size_t(warp) * 32 + lane) * kRecBytes;
  uint64_t olo, ohi;
  ld_rec(oaddr, olo, ohi); // same first poll as the Q = 8 form, before independent page waits
  constexpr uint32_t scale_off = page_scale_off(1, kOprojGroups);
  const int g0 = warp * kOprojGroupsPerWarp;
  float *fold = reinterpret_cast<float *>(smem + kOFoldOff);
  // The final three pages have distinct slots and no subsequent writer.
  // Reuse each broadcast operand across three independent FP32 chains.
  uint32_t pages[nitems];
#pragma unroll
  for (int item = 0; item < nitems; ++item) {
    pages[item] = cons.acquire();
    cons.skip_release();
  }
  const OqOperand oq = finish_operand(oaddr, epoch, olo, ohi);
  __syncwarp();
  float run[nitems][2] = {};
#pragma unroll
  for (int i = 0; i < kOprojGroupsPerWarp; ++i) {
    const OqOperand b = oq_group(oq, i, lane);
#pragma unroll
    for (int item = 0; item < nitems; ++item)
      oproj_step_operand(pages[item], scale_off, make_uint2(b.b0, b.b1), __uint_as_float(b.scale),
                         g0 + i, lane, run[item]);
  }
#pragma unroll
  for (int item = 0; item < nitems; ++item)
    oproj_store_live(fold, warp, item, lane, run[item]);
  consumer_sync();
  // Fused FP32 fold + BF16 wire publication. Mains own rows 0..47 (records 0..7), helpers
  // rows 48..63 (records 8..10).
  constexpr int kMainRecords = 48 / kAttnRsRecElems;
  constexpr int kHelperRecords = (16 + kAttnRsRecElems - 1) / kAttnRsRecElems;
  if (cta < kOprojCtas) {
    if (warp < 2)
      oproj_publish_rows(a, fold, epoch, cta, 24 * warp, 24, 4 * warp, 4, lane);
  } else if (warp < nitems) {
    oproj_publish_rows(a, fold, epoch, oproj_chunk(cta, warp), 16 * warp, 16, kMainRecords,
                       kHelperRecords, lane);
  }
}

} // namespace attn
} // namespace m3
