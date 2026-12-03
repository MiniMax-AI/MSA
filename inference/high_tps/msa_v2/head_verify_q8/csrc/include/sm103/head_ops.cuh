// HEAD NORM and shard-stream device bodies; Q8, contiguous vocab shards of kWorld ranks.
// NORM runs in its own predecessor, writing hidden_norm and the B image through one path.
// All kGrid stream CTAs acquire completed NORM via PDL, then stream their balanced paired pages
// and optional compact tail through eight warp-owned slots. FP32 MMA and the FP32 vector fold
// precede exactly one BF16 logit rounding and deterministic top-1. Every CTA writes eight private
// packed keys; the FINISH successor acquires completed GEMV before reading all kQ x kGrid words.
#pragma once
#include "m3_sync.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace head {

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top) -----------------------------
constexpr uint32_t kFoldPlaneWords = uint32_t(kMmaTok) * 16 * kConsumerWarps;   // 1024
constexpr uint32_t kFoldPlanes    = 2;                                        // tile parity ping-pong
constexpr uint32_t kFoldOff       = 0;
constexpr uint32_t kFoldBytes     = kFoldPlanes * kFoldPlaneWords * 4;         // 8192
constexpr uint32_t kPredOff       = kFoldOff + kFoldBytes;                    // u32 [8] final gids (FINISH)
constexpr uint32_t kRedOff        = kPredOff + 32;                            // f32 [264] NORM statistic partials + rs
constexpr uint32_t kScratchBytes  = 9344;                                     // 73 x 128
static_assert(kRedOff + 264 * 4 <= kScratchBytes, "op scratch fits below the ring");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;                 // 224384
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

__host__ __device__ constexpr uint32_t fold_word(int warp, int rc, int row) {
  const int swizzle = ((row >> 2) & 1) | ((rc >> 1) << 1);
  return uint32_t((rc * 16 + row) * 8 + (warp ^ swizzle));
}
static_assert(kConsumerWarps == 8 && kMmaTok == 8 && kFoldPlaneWords == 1024,
              "vector fold uses eight FP32 K-partials per logit");

constexpr int kFoldThreads = kQ * 16;                       // one thread per (row-of-call, tile row)
constexpr int kFoldWarps = (kFoldThreads + 31) / 32;        // whole warps take part in the width-16 shuffles

// ---- hybrid depth-two page ring: full[s] = one producer arrival + tx bytes; empty[s] = one arrival by the owning warp's
// lane 0. Every physical slot has exactly one producer and one consumer warp. Owner-local item indices select the slot,
// parity and variable-size byte offset through m3_abi.h, so every phase is observed in sequence. --------------------------
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}"
               :: "r"(bar), "r"(parity) : "memory");
}
// Static-smem barrier storage uint64_t bars[2 * kRingSlots]; initialised by producer warp 8 lanes 0..kRingSlots-1.
__device__ __forceinline__ void ring_init_barriers(uint64_t* bars) {
  const int lane = int(threadIdx.x) - kConsumerThreads;
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_init(smem_u32(bars + kRingSlots + lane), 1);
    mbar_fence_init();
  }
}
struct Ring {
  uint32_t ring_s;    // shared address of slot 0
  uint32_t full_s;    // full[0]  (full[s] = full_s + 8 s)
  uint32_t empty_s;   // empty[0]
};
__device__ __forceinline__ Ring make_ring(uint8_t* smem, uint64_t* bars) {
  return Ring{smem_u32(smem + kRingOff), smem_u32(bars), smem_u32(bars + kRingSlots)};
}

// ---- Top-1 order: (value descending, gid ascending). -0.0 == +0.0 compare equal -> the smaller gid (torch.argmax). ----
__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

// Key = [order of the BF16 value][kLocalIdMask - local row][negative zero]: larger value, then
// smaller id, then +0 over -0.
__device__ __forceinline__ uint32_t packed_local_top1(float v, uint32_t g, int rank) {
  uint32_t b = __float_as_uint(v) >> 16;
  const uint32_t neg_zero = b == 0x8000u;
  if ((b & 0x7fffu) == 0u) b = 0u;
  const uint32_t order = (b & 0x8000u) ? (~b & 0xffffu) : (b ^ 0x8000u);
  const uint32_t local = g - uint32_t(rank) * uint32_t(kV16);
  return (order << (kLocalIdBits + 1)) | ((kLocalIdMask - local) << 1) | neg_zero;
}

// ---- NORM statistics -------------------------------------------------------------------------------------------------
// Non-FTZ rsqrt.approx.f32 has maximum relative error 2^-22.9, tighter than the NORM budget of 2^-20.
__device__ __forceinline__ float head_rs(float mean) {
  const float m = __fadd_rn(mean, kRmsNormEps);
  float r;
  asm volatile("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(m));
  return r;
}

// ---- NORM: CTA t normalizes row t (verify) or the selected row (draft) -----------------------------------------------
// z = RN(FP32(x) + FP32(residual)) (x + 0 maps -0.0 to +0.0 as the reference);
// mean uses four FP32 chains per thread and a 256-thread reduction; rs = head_rs(mean).
// n = B(RN(RN(z rs) RN(1 + g))) is written once to hidden_norm and the matching B-fragment image.
__device__ __forceinline__ void norm_row(const HeadArgs& a, uint8_t* arena, uint32_t epoch, int t, uint8_t* smem, int tid,
                                         int lane, int warp) {
  (void)epoch;
  float* red = reinterpret_cast<float*>(smem + kRedOff);
  int row = t;
  if constexpr (kFormDraft) {
    int sel = *a.row_sel - 1;                                 // device word (graph replays change it)
    sel = sel < 0 ? 0 : (sel > a.rows - 1 ? a.rows - 1 : sel);
    row = sel;
  }
  const __nv_bfloat16* xr = a.x + size_t(row) * kH;
  const __nv_bfloat16* rr = a.residual + (kFormDraft ? size_t(0) : size_t(t) * kH);
  static_assert(!kFormDraft, "the norm body is the verify form (Q = 8)");
  {
    // Retain unrounded residual sums until rs is known. Each warp accesses
    // contiguous eight-element vectors for both loads and public stores.
    constexpr int kNormThreads = 128;
    constexpr int kVectors = kH / (8 * kNormThreads);
    float z[8 * kVectors];
    uint4 gamma[kVectors];
    float sums[4] = {0.f, 0.f, 0.f, 0.f};
    if (tid < kNormThreads) {
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      const int vec = tid + i * kNormThreads;
      const uint4 x = reinterpret_cast<const uint4*>(xr)[vec];
      const uint4 r = reinterpret_cast<const uint4*>(rr)[vec];
      gamma[i] = reinterpret_cast<const uint4*>(a.gamma)[vec];
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
      const uint32_t rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[8 * i + 2 * j] = __fadd_rn(bf16_lo(xw[j]), bf16_lo(rw[j]));
        z[8 * i + 2 * j + 1] = __fadd_rn(bf16_hi(xw[j]), bf16_hi(rw[j]));
        const float z0 = z[8 * i + 2 * j], z1 = z[8 * i + 2 * j + 1];
        sums[j] = __fadd_rn(sums[j], __fmul_rn(z0, z0));
        sums[j] = __fadd_rn(sums[j], __fmul_rn(z1, z1));
      }
    }
    }
    const float sum = warp_sum(__fadd_rn(__fadd_rn(sums[0], sums[1]), __fadd_rn(sums[2], sums[3])));
    if (lane == 0) red[warp] = sum;
    asm volatile("bar.sync 1, 128;" ::: "memory");
    // All four active NORM warps read the same four partials and compute the
    // same reciprocal. No rs publication or second CTA barrier is needed.
    const float partial = lane < kNormThreads / 32 ? red[lane] : 0.f;
    const float mean = torch_tree_mean<kH>(partial, lane);
    const float rs = head_rs(mean);
    if (tid < kNormThreads) {
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
      const int vec = tid + i * kNormThreads;
      const uint4 gg = gamma[i];
      const uint32_t gw[4] = {gg.x, gg.y, gg.z, gg.w};
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j], rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float n1 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j + 1], rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        nw[j] = pack_bf16x2(n0, n1);
      }
      reinterpret_cast<uint4*>(a.hidden_norm + size_t(t) * kH)[vec] = make_uint4(nw[0], nw[1], nw[2], nw[3]);
      // Four K steps share one 32-byte B record per consumer lane. Each
      // norm thread owns one disjoint word in each of four such records.
      // Eight adjacent norm threads cover complete sectors without shuffles.
      uint32_t* bp = reinterpret_cast<uint32_t*>(arena + arena::kBImg
          + size_t(vec >> 3) * (4 * kBImgStepBytes) + size_t(t) * 128)
          + (vec & 7);
#pragma unroll
      for (int j = 0; j < 4; ++j) bp[8 * j] = nw[j];
    }
    }
    // The NORM grid's completion publishes every row; head_persistent waits before its B-image reads.
    return;
  }

}

// ---- GEMV: units of this CTA, one K-slice per warp, B fragments in registers -----------------------------------------
// Tile T = units (u0 = begin + 2T, u1 = u0 + 1 if it exists): warp w consumes its items k = 2T, 2T + 1 (K-halves of the lo page
// of u0 + hi page of u1) from its own ring slot, runs 2 x 28 HMMA K-steps into run[4] (rows g8 / g8 + 8 of the tile, columns
// 2t / 2t + 1 = rows of the call), stores the
// partial to the fold buffer; threads (row-of-call rc, tile row r) fold the 8 warp partials through one balanced FP32
// tree = the logit of vocab row local = 8 u + (r & 7), round it ONCE to BF16, mask local >= kV16 / gid >= kVocab,
// reduce the 16 tile rows by the (value, gid) total order and merge into the running best of rc.
__device__ __forceinline__ void gemv_cta(const HeadArgs& a, uint8_t* arena, int cta, uint8_t* smem, int tid,
                                         int lane, int warp, const Ring& ring) {
  float* fold = reinterpret_cast<float*>(smem + kFoldOff);
  cudaGridDependencySynchronize();                         // head_norm completes every NORM/B-image store before these consumers
  // B fragments of this warp's K-slice: lane (tok = lane >> 2, t = lane & 3) holds {b0, b1} of its 56 steps.
  uint32_t breg[2 * kSliceSteps];
  {
    const int tok = lane >> 2;
    static_assert(kSliceSteps % 4 == 0, "complete four-step B groups");
    const uint8_t* bimg = arena + arena::kBImg + size_t(warp) * kSliceSteps * kBImgStepBytes + size_t(lane) * 32;
#pragma unroll
    for (int j = 0; j < kSliceSteps / 4; ++j) {
      if (tok < kQ) {
        asm volatile("ld.global.cg.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(breg[8*j]), "=r"(breg[8*j+1]), "=r"(breg[8*j+2]), "=r"(breg[8*j+3]),
              "=r"(breg[8*j+4]), "=r"(breg[8*j+5]), "=r"(breg[8*j+6]), "=r"(breg[8*j+7])
            : "l"(bimg + size_t(j) * (4 * kBImgStepBytes)) : "memory");
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) breg[8*j+i] = 0u;
      }
    }
  }
  const int u_begin = cta_unit_begin(cta), u_end = cta_unit_end(cta);
  const int ntiles = cta_full_tiles(cta);
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  const int fold_rc = tid >> 4, fold_row = tid & 15;
  const bool fold_live = tid < kFoldThreads;
  uint32_t cta_best_key = 0u;
#pragma unroll 1
  for (int T = 0; T < ntiles; ++T) {
    const int u0 = u_begin + 2 * T;
    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};
    float run2[4] = {0.f, 0.f, 0.f, 0.f};
    float run3[4] = {0.f, 0.f, 0.f, 0.f};
    if (warp < kSpecialWarp) {
#pragma unroll
      for (int h = 0; h < kItemHalves; ++h) {
        const int item = kItemHalves * T + h;
        const uint32_t slot = uint32_t(ring_slot(warp, item));
        ring_mbar_wait(ring.full_s + slot * 8, ring_parity(item));
        const uint32_t s_page = ring.ring_s + ring_off(warp, item) + uint32_t(lane) * 16u;
        uint4 afr = lds_128(s_page);
#pragma unroll
        for (int j = 0; j < kHalfSteps; ++j) {
          uint4 next;
          if (j + 1 < kHalfSteps) next = lds_128(s_page + uint32_t(j + 1) * 512u);
          if (j + 1 == kHalfSteps) {
            __syncwarp();
            if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);
          }
          const int step = kHalfSteps * h + j;
          if ((step & 3) == 0)
            hmma_bf16(run0, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 1)
            hmma_bf16(run1, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 2)
            hmma_bf16(run2, afr, breg[2 * step], breg[2 * step + 1]);
          else
            hmma_bf16(run3, afr, breg[2 * step], breg[2 * step + 1]);
          if (j + 1 < kHalfSteps) afr = next;
        }
      }
    } else {
#pragma unroll
      for (int q = 0; q < 2 * kItemHalves; ++q) {
        const int item = 4 * T + q;
        const uint32_t slot = uint32_t(ring_slot(warp, item));
        ring_mbar_wait(ring.full_s + slot * 8, ring_parity(item));
        const uint32_t s_page = ring.ring_s + ring_off(warp, item) + uint32_t(lane) * 16u;
        uint4 afr = lds_128(s_page);
#pragma unroll
        for (int j = 0; j < kSpecialSteps; ++j) {
          uint4 next;
          if (j + 1 < kSpecialSteps) next = lds_128(s_page + uint32_t(j + 1) * 512u);
          if (j + 1 == kSpecialSteps) {
            __syncwarp();
            if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);
          }
          const int step = kSpecialSteps * q + j;
          if ((step & 3) == 0)
            hmma_bf16(run0, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 1)
            hmma_bf16(run1, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 2)
            hmma_bf16(run2, afr, breg[2 * step], breg[2 * step + 1]);
          else
            hmma_bf16(run3, afr, breg[2 * step], breg[2 * step + 1]);
          if (j + 1 < kSpecialSteps) afr = next;
        }
      }
    }
    float* plane = fold + uint32_t(T & 1) * kFoldPlaneWords;
    plane[fold_word(warp, t2, g8)] = __fadd_rn(__fadd_rn(run0[0], run1[0]), __fadd_rn(run2[0], run3[0]));
    plane[fold_word(warp, t2 + 1, g8)] = __fadd_rn(__fadd_rn(run0[1], run1[1]), __fadd_rn(run2[1], run3[1]));
    plane[fold_word(warp, t2, g8 + 8)] = __fadd_rn(__fadd_rn(run0[2], run1[2]), __fadd_rn(run2[2], run3[2]));
    plane[fold_word(warp, t2 + 1, g8 + 8)] = __fadd_rn(__fadd_rn(run0[3], run1[3]), __fadd_rn(run2[3], run3[3]));
    consumer_sync();
    if (warp < kFoldWarps) {
      float s = 0.f;
      if (fold_live) {
        const uint32_t base = smem_u32(plane) + uint32_t(fold_rc * 16 + fold_row) * 32u;
        const uint32_t first = uint32_t((fold_row >> 2) & 1) * 16u;
        const uint4 p = lds_128(base + first);
        const uint4 q = lds_128(base + (first ^ 16u));
        const float p01 = __fadd_rn(__uint_as_float(p.x), __uint_as_float(p.y));
        const float p23 = __fadd_rn(__uint_as_float(p.z), __uint_as_float(p.w));
        const float q01 = __fadd_rn(__uint_as_float(q.x), __uint_as_float(q.y));
        const float q23 = __fadd_rn(__uint_as_float(q.z), __uint_as_float(q.w));
        s = __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(q01, q23));
      }
      const int local = (fold_row < 8 ? u0 : u0 + 1) * kUnitRows + (fold_row & 7);
      const uint32_t gid = uint32_t(a.rank) * uint32_t(kV16) + uint32_t(local);
      const bool valid = fold_live && local < kV16 && gid < uint32_t(kVocab);
      const float v = valid ? round_bf16(s) : neg_inf();     // exactly one BF16 before comparison
      // Carry the complete value/local-id/sign key through tile and CTA merges.
      // The zero sign is below all id bits, so signed zeros still tie by smaller id.
      const uint32_t key = valid ? packed_local_top1(v, gid, a.rank) : 0u;
      const uint32_t members = 0xffffu << (lane & 16);
      uint32_t winner;
      asm volatile("redux.sync.max.u32 %0, %1, %2;" : "=r"(winner) : "r"(key), "r"(members));
      if (fold_live && fold_row == 0) cta_best_key = max(cta_best_key, winner);
    }
  }

  // An odd balanced range keeps its final eight rows in this CTA. One whole 14336-B compact item carries all
  // 56 valid A steps; the tensor core upper rows are exact zero and the vector fold uses the same association.
  if (cta_has_tail(cta)) {
    const int tail_unit = u_end - 1;
    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};
    float run2[4] = {0.f, 0.f, 0.f, 0.f};
    float run3[4] = {0.f, 0.f, 0.f, 0.f};
    if (warp < kSpecialWarp) {
      const int item = kItemHalves * ntiles;
      const uint32_t slot = uint32_t(ring_slot(warp, item));
      ring_mbar_wait(ring.full_s + slot * 8, ring_parity(item));
      const uint32_t s_page = ring.ring_s + ring_off(warp, item) + uint32_t(lane) * 8u;
      uint2 af = lds_64(s_page);
#pragma unroll
      for (int j = 0; j < kSliceSteps; ++j) {
        uint2 next;
        if (j + 1 < kSliceSteps) next = lds_64(s_page + uint32_t(j + 1) * 256u);
        if (j + 1 == kSliceSteps) {
          __syncwarp();
          if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);
        }
        const uint4 afr = make_uint4(af.x, 0u, af.y, 0u);
        if ((j & 3) == 0)
          hmma_bf16(run0, afr, breg[2 * j], breg[2 * j + 1]);
        else if ((j & 3) == 1)
          hmma_bf16(run1, afr, breg[2 * j], breg[2 * j + 1]);
        else if ((j & 3) == 2)
          hmma_bf16(run2, afr, breg[2 * j], breg[2 * j + 1]);
        else
          hmma_bf16(run3, afr, breg[2 * j], breg[2 * j + 1]);
        if (j + 1 < kSliceSteps) af = next;
      }
    } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int item = 4 * ntiles + h;
        const uint32_t slot = uint32_t(ring_slot(warp, item));
        ring_mbar_wait(ring.full_s + slot * 8, ring_parity(item));
        const uint32_t s_page = ring.ring_s + ring_off(warp, item) + uint32_t(lane) * 8u;
        uint2 af = lds_64(s_page);
#pragma unroll
        for (int j = 0; j < kSliceSteps / 2; ++j) {
          uint2 next;
          if (j + 1 < kSliceSteps / 2) next = lds_64(s_page + uint32_t(j + 1) * 256u);
          if (j + 1 == kSliceSteps / 2) {
            __syncwarp();
            if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);
          }
          const int step = (kSliceSteps / 2) * h + j;
          const uint4 afr = make_uint4(af.x, 0u, af.y, 0u);
          if ((step & 3) == 0)
            hmma_bf16(run0, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 1)
            hmma_bf16(run1, afr, breg[2 * step], breg[2 * step + 1]);
          else if ((step & 3) == 2)
            hmma_bf16(run2, afr, breg[2 * step], breg[2 * step + 1]);
          else
            hmma_bf16(run3, afr, breg[2 * step], breg[2 * step + 1]);
          if (j + 1 < kSliceSteps / 2) af = next;
        }
      }
    }
    float* plane = fold + uint32_t(ntiles & 1) * kFoldPlaneWords;
    plane[fold_word(warp, t2, g8)] = __fadd_rn(__fadd_rn(run0[0], run1[0]), __fadd_rn(run2[0], run3[0]));
    plane[fold_word(warp, t2 + 1, g8)] = __fadd_rn(__fadd_rn(run0[1], run1[1]), __fadd_rn(run2[1], run3[1]));
    plane[fold_word(warp, t2, g8 + 8)] = __fadd_rn(__fadd_rn(run0[2], run1[2]), __fadd_rn(run2[2], run3[2]));
    plane[fold_word(warp, t2 + 1, g8 + 8)] = __fadd_rn(__fadd_rn(run0[3], run1[3]), __fadd_rn(run2[3], run3[3]));
    consumer_sync();
    if (warp < kFoldWarps) {
      float s = 0.f;
      if (fold_live) {
        const uint32_t base = smem_u32(plane) + uint32_t(fold_rc * 16 + fold_row) * 32u;
        const uint32_t first = uint32_t((fold_row >> 2) & 1) * 16u;
        const uint4 p = lds_128(base + first);
        const uint4 q = lds_128(base + (first ^ 16u));
        const float p01 = __fadd_rn(__uint_as_float(p.x), __uint_as_float(p.y));
        const float p23 = __fadd_rn(__uint_as_float(p.z), __uint_as_float(p.w));
        const float q01 = __fadd_rn(__uint_as_float(q.x), __uint_as_float(q.y));
        const float q23 = __fadd_rn(__uint_as_float(q.z), __uint_as_float(q.w));
        s = __fadd_rn(__fadd_rn(p01, p23), __fadd_rn(q01, q23));
      }
      const int local = tail_unit * kUnitRows + (fold_row & 7);
      const uint32_t gid = uint32_t(a.rank) * uint32_t(kV16) + uint32_t(local);
      const bool valid = fold_live && fold_row < 8 && local < kV16 && gid < uint32_t(kVocab);
      const float v = valid ? round_bf16(s) : neg_inf();
      const uint32_t key = valid ? packed_local_top1(v, gid, a.rank) : 0u;
      const uint32_t members = 0xffffu << (lane & 16);
      uint32_t winner;
      asm volatile("redux.sync.max.u32 %0, %1, %2;" : "=r"(winner) : "r"(key), "r"(members));
      if (fold_live && fold_row == 0) cta_best_key = max(cta_best_key, winner);
    }
  }
  if (fold_live && fold_row == 0) {
    auto* slot = reinterpret_cast<uint32_t*>(arena + arena::local_cta_off(fold_rc, cta));
    *slot = cta_best_key;
  }
  // head_finish_pdl acquires the completed head_persistent grid before reading any private key. No CTA-local reader or shared-memory reuse follows.
}

// ---- producer: seven regular depth-two streams plus one half-size depth-two stream -----------------------------------------
__device__ __forceinline__ void producer_issue(const Ring& ring, uint64_t policy, int warp, int item,
                                                const uint8_t* src, uint32_t bytes) {
  const uint32_t slot = uint32_t(ring_slot(warp, item));
  ring_mbar_wait(ring.empty_s + slot * 8, ring_parity(item) ^ 1u);
  const uint32_t full = ring.full_s + slot * 8;
  const uint32_t dst = ring.ring_s + ring_off(warp, item);
  mbar_arrive_expect_tx(full, bytes);
  bulk_g2s_hint(dst, src, bytes, full, policy);
}

__device__ __forceinline__ void producer_main(const HeadArgs& a, int cta, const Ring& ring) {
  const uint64_t policy = l2_evict_first();                 // streamed once per call: do not displace L2 for peers' data
  const int ntiles = cta_full_tiles(cta);
#pragma unroll 1
  for (int T = 0; T < ntiles; ++T) {
#pragma unroll 1
    for (int h = 0; h < kItemHalves; ++h) {
      const int item = kItemHalves * T + h;
      const int special = 2 * item;
      const size_t half_off = size_t(h) * kHalfPageBytes;
      const uint8_t* special_src = a.pages + full_page_off(cta, T, kSpecialWarp) + half_off;
      producer_issue(ring, policy, kSpecialWarp, special, special_src, kSpecialItemBytes);
#pragma unroll 1
      for (int w = 0; w < kSpecialWarp; ++w)
        producer_issue(ring, policy, w, item, a.pages + full_page_off(cta, T, w) + half_off,
                       kHalfPageBytes);
      producer_issue(ring, policy, kSpecialWarp, special + 1, special_src + kSpecialItemBytes,
                     kSpecialItemBytes);
    }
  }
  if (cta_has_tail(cta)) {
    const int item = kItemHalves * ntiles;
    const int special = 2 * item;
    const uint8_t* special_src = a.pages + tail_page_off(cta, kSpecialWarp);
    producer_issue(ring, policy, kSpecialWarp, special, special_src, kSpecialItemBytes);
#pragma unroll 1
    for (int w = 0; w < kSpecialWarp; ++w)
      producer_issue(ring, policy, w, item, a.pages + tail_page_off(cta, w), kUnitPageBytes);
    producer_issue(ring, policy, kSpecialWarp, special + 1, special_src + kSpecialItemBytes,
                   kSpecialItemBytes);
  }
}

}  // namespace head
}  // namespace m3
