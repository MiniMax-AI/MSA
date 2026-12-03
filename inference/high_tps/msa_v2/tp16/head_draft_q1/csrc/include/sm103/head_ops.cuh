// HEAD persistent kernel OP bodies (16 ranks, TP16 over contiguous vocab rows): the one-row Gemma norm, the
// BF16 HMMA m16n8k16 stream of the 179 MB weight shard, the packed-key top-1 and the last-arrival election.
//
// CTA roles (152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers; every CTA streams weights):
//   NORM   every CTA     selected row: z = RN(x + residual), torch-order FP32 statistics, FP64-refined reciprocal sqrt,
//                        B(RN(RN(z rs) RN(1 + g))) -> private B image; CTA zero exports the same words as hidden_norm
//   GEMV   all CTAs      five full 16-row base tiles plus, on 86 CTAs, one independent four-vocab-row tail task; warp w owns
//                        K-slice [896 w, +896) with the B fragments of all kQ rows in registers; A half-tile pages arrive
//                        through three grouped ring stages (four K-quarter items per warp per tile); retain the live-column FP32
//                        partials for all tiles, then fold once in fixed K-slice order -> ONE BF16 per logit -> CTA top-1
//   FINISH last arrival  warp zero acquires the integer-max rank winner and publishes to the other 15 ranks,
//                        then hardware reductions select score and smaller source rank -> predict / top_logit.
// Counter kCntLocal is monotonic (152 arrivals per epoch). There is no norm rendezvous: every CTA's B image is private.
// Records: rank key 4 B; exchange 8 B {key, epoch} with two parity banks
// (epoch & 1): a rank reaches epoch e+2 only after completing e+1, which needs every peer's epoch-(e+1) record, which a peer
// publishes only after finishing its epoch-e kernel (stream order) -> the parity-(e & 1) slots are never overwritten
// before their epoch-e readers are done.
#pragma once
#include "m3_sync.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace head {

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top) -----------------------------
constexpr uint32_t kFoldOff       = 0;                                        // f32 [tile][8 warp][16 row] live-column partials
constexpr uint32_t kFoldBytes     = uint32_t(kConsumerWarps) * kMmaTok * 16 * 4;   // 4096
constexpr uint32_t kBestKeyOff    = kFoldOff + kFoldBytes + 32;               // u32 [8] ordered tile-winner keys (the 32 B below are unused)
constexpr uint32_t kRedOff        = kBestKeyOff + 64;                         // f32 [264] NORM statistic partials + rs (the 32 B below are unused)
constexpr uint32_t kScratchBytes  = 5376;                                     // 42 x 128
static_assert(kRedOff + 264 * 4 <= kScratchBytes, "op scratch fits below the ring");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kPrivateBOff = kRingOff + kRingBytes;                     // 177408
// Q=1 uses only four B-fragment lanes. Store each lane's two-step groups contiguously so one LDS.128 replaces
// two LDS.64 instructions. One 16-byte pad group makes the four simultaneous LDS.128 lane accesses bank-disjoint:
// lane starts are 116 words apart, i.e. banks {0,20,8,28} modulo 32.
constexpr int kPrivateBLiveLanes = 4;
constexpr int kPrivateBStepPairs = kSliceSteps / 2;                           // 28
constexpr uint32_t kPrivateBPairBytes = 16;
constexpr uint32_t kPrivateBLaneStride = uint32_t(kPrivateBStepPairs + 1) * kPrivateBPairBytes; // 464
constexpr uint32_t kPrivateBWarpBytes = uint32_t(kPrivateBLiveLanes - 1) * kPrivateBLaneStride
                                      + uint32_t(kPrivateBStepPairs) * kPrivateBPairBytes;       // 1840
constexpr uint32_t kPrivateBBytes = uint32_t(kConsumerWarps) * kPrivateBWarpBytes;               // 14720
constexpr uint32_t kDynamicSmemBytes = kPrivateBOff + kPrivateBBytes;           // 192128
static_assert(kPrivateBLaneStride % 16u == 0u && (kPrivateBLaneStride / 4u) % 32u == 20u,
              "private-B lane stride is LDS.128 aligned and bank-disjoint");
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

// Q=1 deferred fold: retain only the live MMA column for every tile until the
// stream finishes. Each (tile, K-slice warp) owns a disjoint 16-float region.
static_assert(kFormDraft && kQ == 1, "deferred fold is the draft HEAD form");
static_assert(kMaxTilesPerCta * kConsumerWarps * 16 * sizeof(float) <= kFoldBytes,
              "all live-column partials fit in the existing fold allocation");
static_assert(kMaxTilesPerCta + 1 <= 8, "u32 [8] holds the five tile keys and the tail key");

// ---- grouped phase-synchronous page ring: full[s] has one producer arrival plus exact tx bytes; empty[s] has one
// arrival from lane zero of each of the two consumer warps in that producer's group. Both consumers observe every
// group phase, so the common item-index parity cannot drift between the paired warp streams. -------------------------
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}"
               :: "r"(bar), "r"(parity) : "memory");
}
// Static-smem barrier storage uint64_t bars[2 * kRingSlots]; producer warp 8 lanes 0..11 initialize the stages.
__device__ __forceinline__ void ring_init_barriers(uint64_t* bars) {
  const int lane = int(threadIdx.x) - kConsumerThreads;
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_init(smem_u32(bars + kRingSlots + lane), kWarpsPerRingGroup);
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

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

// Current-call integer order of the already-BF16-rounded score and local row.
// Zero is empty. Both zero signs have the same score-order field; a final bit
// preserves the winning row's sign without changing the smaller-row tie rule.
// The rank's running key lives in the arena word arena::kLocalTop1Key.
static_assert(kV16 < 32768, "the row field of the packed key is 15 bits");
__device__ __forceinline__ uint32_t* local_top1_key(uint8_t* arena) {
  return reinterpret_cast<uint32_t*>(arena + arena::kLocalTop1Key);
}
__device__ __forceinline__ uint32_t pack_top1(float v, uint32_t g, int rank) {
  const uint32_t row = g - uint32_t(rank) * uint32_t(kV16);
  if (v != v || row >= uint32_t(kV16)) return 0u;
  const uint32_t bits = __float_as_uint(v) >> 16;
  uint32_t order = bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u);
  if ((bits & 0x7fffu) == 0) order = 0x8000u;
  return (order << 16) | ((0x7fffu - row) << 1) | (bits >> 15);
}
__device__ __forceinline__ void unpack_top1(uint32_t key, int rank, float& v, uint32_t& g) {
  if (key == 0u) { v = neg_inf(); g = 0xffffffffu; return; }
  const uint32_t order = key >> 16;
  uint32_t bits = order ^ ((order & 0x8000u) ? 0x8000u : 0xffffu);
  if (order == 0x8000u) bits = (key & 1u) << 15;
  v = __uint_as_float(bits << 16);
  g = uint32_t(rank) * uint32_t(kV16) + 0x7fffu - ((key & 0xffffu) >> 1);
}
__device__ __forceinline__ uint32_t local_top1_load(uint8_t* arena) {
  uint32_t x;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
               : "=r"(x) : "l"(local_top1_key(arena)) : "memory");
  return x;
}
__device__ __forceinline__ void local_top1_atomic_merge(uint8_t* arena, uint32_t desired) {
  // The current-call key can only increase; a stale lower observation may
  // cause an extra max, but never suppresses a necessary update. The word is 0
  // at kernel entry because the previous call reset it before it completed:
  // consecutive calls must be fully ordered (no programmatic dependency across calls).
  if (desired > local_top1_load(arena)) {
    asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;"
                 :: "l"(local_top1_key(arena)), "r"(desired) : "memory");
  }
}

// ---- NORM statistics -------------------------------------------------------------------------------------------------
// Reciprocal square root of m = RN(mean + eps): the rsqrt.approx.f32 estimate (relative error <= 2^-22.9), one FP64
// Newton step and one FP32 rounding. The pre-rounding error is <= 2^-44 relative, so the result is the correctly
// rounded FP32 of m^-1/2 except when m^-1/2 lies within ~2^-45 of a rounding boundary, where it is 1 ulp (2^-23
// relative) off -- inside the 2^-20 budget of the norm statistic.
__device__ __forceinline__ float head_rs(float mean) {
  const float m = __fadd_rn(mean, kRmsNormEps);
  float estimate;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(estimate) : "f"(m));
  // For an overflowed statistic (m = +inf) the estimate is zero and the norm's reciprocal is zero.
  if (estimate == 0.f) return estimate;
  const double y = double(estimate);
  const double e = __fma_rn(-double(m), __dmul_rn(y, y), 1.0);
  return __double2float_rn(__fma_rn(__dmul_rn(0.5, y), e, y));
}
// Q = 1: torch reduces (z*z).mean(-1) of ONE [1, 7168] row with torch_reduce_bw(1, 7168) == 512 lanes (ATen Reduce.cuh):
// torch lane L takes float4 vectors L + 512 i (four for L < 256, three for L >= 256) into four accumulators from zero,
// combines ((a0 + a1) + a2) + a3; block_x_reduce folds v[l] = RN(v[l] + v[l + off]) for off = 256, 128, 64, 32, then
// the 32-lane shfl_down tree (torch_tree_mean). Consumer thread tid carries torch lanes tid and tid + 256 and performs
// the off = 256 fold itself; warp 0 performs the 128 / 64 / 32 folds.
__device__ __forceinline__ void acc4(float (&a)[4], const ZSqBf16Add& q4, int vec) {
  const float4 v = q4(vec);
  a[0] = __fadd_rn(a[0], v.x); a[1] = __fadd_rn(a[1], v.y); a[2] = __fadd_rn(a[2], v.z); a[3] = __fadd_rn(a[3], v.w);
}
__device__ __forceinline__ float torch_lane512_partial(const ZSqBf16Add& q4, int tid) {
  float a[4] = {0.f, 0.f, 0.f, 0.f};   // torch lane tid:       vectors tid, tid + 512, tid + 1024, tid + 1536
  float b[4] = {0.f, 0.f, 0.f, 0.f};   // torch lane tid + 256: vectors tid + 256, tid + 768, tid + 1280
  acc4(a, q4, tid); acc4(a, q4, tid + 512); acc4(a, q4, tid + 1024); acc4(a, q4, tid + 1536);
  acc4(b, q4, tid + 256); acc4(b, q4, tid + 768); acc4(b, q4, tid + 1280);
  const float pa = __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), a[2]), a[3]);
  const float pb = __fadd_rn(__fadd_rn(__fadd_rn(b[0], b[1]), b[2]), b[3]);
  return __fadd_rn(pa, pb);            // block_x_reduce fold off = 256: v[tid] + v[tid + 256]
}
__device__ __forceinline__ float torch_mean_from_256(const float* red, int lane) {
  const float s2a = __fadd_rn(red[lane], red[lane + 128]);          // off 128
  const float s2b = __fadd_rn(red[lane + 32], red[lane + 160]);
  const float s2c = __fadd_rn(red[lane + 64], red[lane + 192]);
  const float s2d = __fadd_rn(red[lane + 96], red[lane + 224]);
  const float s3a = __fadd_rn(s2a, s2c);                            // off 64
  const float s3b = __fadd_rn(s2b, s2d);
  const float s4 = __fadd_rn(s3a, s3b);                             // off 32
  return torch_tree_mean<kH>(s4, lane);
}

// ---- NORM: every CTA normalizes the selected row into its private B image -------------------------------------------
// z = RN(FP32(x) + FP32(residual)) (the draft residual is the all-zero row: x + 0 maps -0.0 to +0.0 exactly as the reference);
// mean = torch's CUDA reduce order of the form's shape (Q = 8: 64 lanes, Q = 1: 512 lanes); rs = head_rs(mean);
// n = B(RN(RN(z rs) RN(1 + g))) -> private B steps 2g,2g+1; CTA zero also exports those same words as hidden_norm.
__device__ __forceinline__ void norm_row(const HeadArgs& a, uint8_t* arena, uint32_t epoch, int t, uint8_t* smem, int tid,
                                         int lane, int warp) {
  (void)epoch;
  (void)arena;
  float* red = reinterpret_cast<float*>(smem + kRedOff);
  int row = t;
  if constexpr (kFormDraft) {
    int sel = *a.row_sel - 1;                                 // device word (graph replays change it)
    sel = sel < 0 ? 0 : (sel > a.rows - 1 ? a.rows - 1 : sel);
    row = sel;
  }
  const __nv_bfloat16* xr = a.x + size_t(row) * kH;
  const __nv_bfloat16* rr = a.residual + (kFormDraft ? size_t(0) : size_t(t) * kH);
  if constexpr (kFormDraft) {
    static_assert(!kFormDraft || torch_reduce_bw(kQ, kH) == 512,
                  "Q = 1 statistic: one 512-lane torch block");
    red[tid] = torch_lane512_partial(ZSqBf16Add{xr, rr}, tid);
    consumer_sync();
    if (warp == 0) {
      const float mean = torch_mean_from_256(red, lane);
      if (lane == 0) red[256] = head_rs(mean);
    }
  } else {
    static_assert(kFormDraft || torch_reduce_bw(kQ, kH) == 64,
                  "Q = 8 statistic: 64 torch lanes per row");
    if (warp == 0) {
      const float mean = torch_mean_sq_warp<kH, 64>(ZSqBf16Add{xr, rr}, lane);
      if (lane == 0) red[256] = head_rs(mean);
    }
  }
  consumer_sync();
  const float rs = red[256];
  // Each warp writes exactly the B slice consumed by its own GEMV lanes.
  static_assert(kSliceK % 32 == 0 && kSliceK / 32 <= 32, "warp-private norm groups");
  if (lane < kSliceK / 32) {
    const int g = warp * (kSliceK / 32) + lane;
    const uint4* xv = reinterpret_cast<const uint4*>(xr + g * 32);
    const uint4* rv = reinterpret_cast<const uint4*>(rr + g * 32);
    const uint4* gv = reinterpret_cast<const uint4*>(a.gamma + g * 32);
    uint32_t nw[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 x = xv[i], r = rv[i], gg = gv[i];
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float z0 = __fadd_rn(bf16_lo(xw[j]), bf16_lo(rw[j]));
        const float z1 = __fadd_rn(bf16_hi(xw[j]), bf16_hi(rw[j]));
        const float n0 = __fmul_rn(__fmul_rn(z0, rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float n1 = __fmul_rn(__fmul_rn(z1, rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        nw[4 * i + j] = pack_bf16x2(n0, n1);                 // ONE BF16 at hidden_norm
      }
    }
    // CTA zero exports the very same BF16 words used by its own contraction.
    // All other CTAs run this identical norm path into their private B image.
    if (blockIdx.x == 0) {
      uint4* out = reinterpret_cast<uint4*>(a.hidden_norm + size_t(t) * kH + g * 32);
      out[0] = make_uint4(nw[0], nw[1], nw[2], nw[3]);
      out[1] = make_uint4(nw[4], nw[5], nw[6], nw[7]);
      out[2] = make_uint4(nw[8], nw[9], nw[10], nw[11]);
      out[3] = make_uint4(nw[12], nw[13], nw[14], nw[15]);
    }
    // Lane-major private-B image. This normalization lane owns two adjacent K16 steps and writes one 16-byte
    // group for each of the four live B-fragment lanes. The consumer later reconstructs the identical breg order.
    uint8_t* bp = smem + kPrivateBOff + size_t(warp) * kPrivateBWarpBytes + size_t(lane) * kPrivateBPairBytes;
    *reinterpret_cast<uint4*>(bp + 0u * kPrivateBLaneStride) = make_uint4(nw[0], nw[4], nw[8], nw[12]);
    *reinterpret_cast<uint4*>(bp + 1u * kPrivateBLaneStride) = make_uint4(nw[1], nw[5], nw[9], nw[13]);
    *reinterpret_cast<uint4*>(bp + 2u * kPrivateBLaneStride) = make_uint4(nw[2], nw[6], nw[10], nw[14]);
    *reinterpret_cast<uint4*>(bp + 3u * kPrivateBLaneStride) = make_uint4(nw[3], nw[7], nw[11], nw[15]);
  }
  __syncwarp();                                             // same-warp writers publish their disjoint B slice
}

// ---- GEMV: units of this CTA, one K-slice per warp, B fragments in registers -----------------------------------------
// Every CTA first consumes five full base tiles. CTAs 0..85 also consume one independent four-vocab-row tail task.
// Its eight warp partials stay in this CTA and fold in ordinary-tile K order. Base and tail winners are rounded ONCE
// to BF16, masked, and merged with the same (value desc, gid asc) total order.
__device__ __forceinline__ bool gemv_cta(const HeadArgs& a, uint8_t* arena, uint32_t epoch, int cta, uint8_t* smem, int tid,
                                         int lane, int warp, const Ring& ring) {
  float* fold = reinterpret_cast<float*>(smem + kFoldOff);
  uint32_t* best_key = reinterpret_cast<uint32_t*>(smem + kBestKeyOff);
  // B fragments of this warp's K-slice. Only lanes 0..3 are live at Q=1; one conflict-free LDS.128 loads the
  // {b0,b1} pairs of two consecutive K16 steps from the lane-major private image.
  uint32_t breg[2 * kSliceSteps];
  {
    const uint8_t* bimg = smem + kPrivateBOff + size_t(warp) * kPrivateBWarpBytes
                        + size_t(lane) * kPrivateBLaneStride;
#pragma unroll
    for (int j = 0; j < kPrivateBStepPairs; ++j) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (lane < kPrivateBLiveLanes) v = *reinterpret_cast<const uint4*>(bimg + size_t(j) * kPrivateBPairBytes);
      breg[4 * j] = v.x;
      breg[4 * j + 1] = v.y;
      breg[4 * j + 2] = v.z;
      breg[4 * j + 3] = v.w;
    }
  }
  const int u_begin = base_unit_begin(cta);
  constexpr int ntiles = kBaseTilesPerCta;
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll 1
  for (int T = 0; T < ntiles; ++T) {
    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};
    float run2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < kItemHalves; ++h) {
      const int k = kItemHalves * T + h;                    // this warp's item counter (== the producer's for this slot)
      const uint32_t slot = uint32_t(ring_slot(warp, k));
      ring_mbar_wait(ring.full_s + slot * 8, ring_parity(k));
      const uint32_t member = uint32_t(ring_member(warp));
      const uint32_t step_s = ring.ring_s + slot * kRingSlotBytes + member * kMemberFullItemBytes;
      static_assert(kHalfSteps == 14, "three-chain A-fragment pipeline is specialized to 14-step quarters");
      const int base = kHalfSteps * h;
      uint4 a0 = ldsm_16x16_a_b16(step_s, lane);
      uint4 a1 = ldsm_16x16_a_b16(step_s + 512u, lane);
      uint4 a2 = ldsm_16x16_a_b16(step_s + 1024u, lane);
#pragma unroll
      for (int j = 0; j < 9; j += 3) {
        const uint4 n0 = ldsm_16x16_a_b16(step_s + uint32_t(j + 3) * 512u, lane);
        hmma_bf16(run0, a0, breg[2 * (base + j)], breg[2 * (base + j) + 1]);
        const uint4 n1 = ldsm_16x16_a_b16(step_s + uint32_t(j + 4) * 512u, lane);
        hmma_bf16(run1, a1, breg[2 * (base + j + 1)], breg[2 * (base + j + 1) + 1]);
        const uint4 n2 = ldsm_16x16_a_b16(step_s + uint32_t(j + 5) * 512u, lane);
        hmma_bf16(run2, a2, breg[2 * (base + j + 2)], breg[2 * (base + j + 2) + 1]);
        a0 = n0;
        a1 = n1;
        a2 = n2;
      }
      // a0..a2 now hold steps 9..11. The two remaining loads are interleaved with those HMMAs so the
      // step-12/13 updates stay separated from the preceding update of the same accumulator chain.
      hmma_bf16(run0, a0, breg[2 * (base + 9)], breg[2 * (base + 9) + 1]);
      const uint4 t0 = ldsm_16x16_a_b16(step_s + 12u * 512u, lane);
      hmma_bf16(run1, a1, breg[2 * (base + 10)], breg[2 * (base + 10) + 1]);
      const uint4 t1 = ldsm_16x16_a_b16(step_s + 13u * 512u, lane);
      hmma_bf16(run2, a2, breg[2 * (base + 11)], breg[2 * (base + 11) + 1]);
      hmma_bf16(run0, t0, breg[2 * (base + 12)], breg[2 * (base + 12) + 1]);
      hmma_bf16(run1, t1, breg[2 * (base + 13)], breg[2 * (base + 13) + 1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);  // the slot is free once every lane's fragments were read
    }
    float run[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) run[i] = __fadd_rn(__fadd_rn(run0[i], run1[i]), run2[i]);
    // The seven zero MMA columns have no public consumer. No tile overwrites
    // another tile's partials, so other warps can proceed without a CTA barrier.
    if (t2 == 0) {
      fold[(T * kConsumerWarps + warp) * 16 + g8] = run[0];
      fold[(T * kConsumerWarps + warp) * 16 + g8 + 8] = run[2];
    }
  }

  // Four K224 segments occupy four groups of four A rows and B columns 0..3.
  // Only C[row, row/4] is live; the other columns never enter a logit or compare.
  // The full base B array is dead here; this short tail array has only 28 registers.
  const int task = tail_task(cta);
  if (task >= 0) {
    uint32_t tail_breg[2 * kTailSteps];
    const int column = lane >> 2;
    const int live_column = column < kTailSegments ? column : 0;
    const int first_pair = live_column * (kTailSteps / 2);
    const uint8_t* tail_bimg = smem + kPrivateBOff + size_t(warp) * kPrivateBWarpBytes
        + size_t(lane & 3) * kPrivateBLaneStride + size_t(first_pair) * kPrivateBPairBytes;
#pragma unroll
    for (int p = 0; p < kTailSteps / 2; ++p) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (column < kTailSegments)
        v = *reinterpret_cast<const uint4*>(tail_bimg + size_t(p) * kPrivateBPairBytes);
      tail_breg[4 * p] = v.x;
      tail_breg[4 * p + 1] = v.y;
      tail_breg[4 * p + 2] = v.z;
      tail_breg[4 * p + 3] = v.w;
    }
    float run0[4] = {0.f, 0.f, 0.f, 0.f};
    float run1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int h = 0; h < kTailItems; ++h) {
      const int k = kItemHalves * kBaseTilesPerCta + h;
      const uint32_t slot = uint32_t(ring_slot(warp, k));
      ring_mbar_wait(ring.full_s + slot * 8, ring_parity(k));
      const uint32_t member = uint32_t(ring_member(warp));
      const uint32_t step_s = ring.ring_s + slot * kRingSlotBytes + member * kTailWarpItemBytes;
      uint4 a0 = ldsm_16x16_a_b16(step_s, lane);
      uint4 a1 = ldsm_16x16_a_b16(step_s + 512u, lane);
#pragma unroll
      for (int j = 0; j < kTailSteps - 2; j += 2) {
        const uint4 n0 = ldsm_16x16_a_b16(step_s + uint32_t(j + 2) * 512u, lane);
        const uint4 n1 = ldsm_16x16_a_b16(step_s + uint32_t(j + 3) * 512u, lane);
        hmma_bf16(run0, a0, tail_breg[2 * j], tail_breg[2 * j + 1]);
        hmma_bf16(run1, a1, tail_breg[2 * (j + 1)], tail_breg[2 * (j + 1) + 1]);
        a0 = n0;
        a1 = n1;
      }
      hmma_bf16(run0, a0, tail_breg[2 * (kTailSteps - 2)], tail_breg[2 * (kTailSteps - 2) + 1]);
      hmma_bf16(run1, a1, tail_breg[2 * (kTailSteps - 1)], tail_breg[2 * (kTailSteps - 1) + 1]);
      __syncwarp();
      if (lane == 0) mbar_arrive(ring.empty_s + slot * 8);
    }
    float run[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) run[i] = __fadd_rn(run0[i], run1[i]);
    constexpr int kTailFoldBase = kBaseTilesPerCta * kConsumerWarps * 16;
    // For owner lane 4*r, segment 0 is local d0; segment 1 is d1 at lane 4*r+16;
    // segments 2/3 are d2/d3 at lanes 4*r+1/+17. All lanes participate before publication.
    const float p1 = __shfl_xor_sync(0xffffffffu, run[1], 16);
    const float p2 = __shfl_xor_sync(0xffffffffu, run[2], 1);
    const float p3 = __shfl_xor_sync(0xffffffffu, run[3], 17);
    if (t2 == 0 && g8 < kRowsPerTailTask) {
      fold[kTailFoldBase + warp * kRowsPerTailTask + g8] =
          __fadd_rn(__fadd_rn(run[0], p1), __fadd_rn(p2, p3));
    }
  }

  consumer_sync();                                           // all base and optional tail partials precede folds
  if (warp < ntiles) {
    const int T = warp, r = lane & 15;
    const int u0 = u_begin + 2 * T;
    const bool live = lane < 16;
    float s = 0.f;
    if (live) {
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        s = __fadd_rn(s, fold[(T * kConsumerWarps + w) * 16 + r]);
    }
    const int local = (r < 8 ? u0 : u0 + 1) * kUnitRows + (r & 7);
    const uint32_t gid = uint32_t(a.rank) * uint32_t(kV16) + uint32_t(local);
    const bool valid = live && local < kV16 && gid < uint32_t(kVocab);
    const float v = valid ? round_bf16(s) : neg_inf();        // exactly one BF16 rounding, before the integer ordering
    const uint32_t g = valid ? gid : 0xffffffffu;
    const uint32_t key = __reduce_max_sync(0xffffffffu, pack_top1(v, g, a.rank));
    if (lane == 0) best_key[T] = key;
  }
  if (warp == kBaseTilesPerCta && task >= 0) {
    constexpr int kTailFoldBase = kBaseTilesPerCta * kConsumerWarps * 16;
    float s = 0.f;
    if (lane < kRowsPerTailTask) {
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        s = __fadd_rn(s, fold[kTailFoldBase + w * kRowsPerTailTask + lane]);
    }
    const int extra = task >> 1, row_half = task & 1;
    const int local = (kBaseUnits + extra) * kUnitRows + row_half * kRowsPerTailTask + lane;
    const uint32_t gid = uint32_t(a.rank) * uint32_t(kV16) + uint32_t(local);
    const bool valid = lane < kRowsPerTailTask && local < kV16 && gid < uint32_t(kVocab);
    const float v = valid ? round_bf16(s) : neg_inf();
    const uint32_t g = valid ? gid : 0xffffffffu;
    const uint32_t key = __reduce_max_sync(0xffffffffu, pack_top1(v, g, a.rank));
    if (lane == 0) best_key[kBaseTilesPerCta] = key;
  }
  consumer_sync();                                           // base and optional four-row tail winners precede CTA top-1
  if (warp == 0) {
    const int winner_count = ntiles + (task >= 0 ? 1 : 0);
    const uint32_t key = __reduce_max_sync(0xffffffffu, lane < winner_count ? best_key[lane] : 0u);
    if (lane == 0) {
      local_top1_atomic_merge(arena, key);
    }
  }
  if (warp == 0) {
    uint32_t old_arrivals = 0;
    if (lane == 0) {
      // This thread wrote the local record and completed its rank maximum.
      // The returned count elects one finishing warp and acquires prior arrivals.
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                   : "=r"(old_arrivals)
                   : "l"(Counter::at(arena, kCntLocal).word), "r"(1u) : "memory");
    }
    old_arrivals = __shfl_sync(0xffffffffu, old_arrivals, 0);
    if (old_arrivals + 1u == uint32_t(kGrid) * epoch) {
      __syncwarp();
      return true;
    }
  }
  return false;
}

// ---- producer: one contiguous grouped copy per phase (weights are static; no norm dependency) ------------------------------
// Items 0..19 are the five full base tiles. CTAs 0..85 then issue item 20 for one compact four-row task; each
// producer copies its 14336-B two-warp group item, and both paired consumers observe every phase.
__device__ __forceinline__ void producer_main(const HeadArgs& a, int cta, const Ring& ring, int producer) {
  const uint64_t policy = l2_evict_first();                 // streamed once per call: do not displace L2 for peers' data
  const int u_begin = base_unit_begin(cta);
#pragma unroll 1
  for (int T = 0; T < kBaseTilesPerCta; ++T) {
    const int u0 = u_begin + 2 * T;
#pragma unroll 1
    for (int h = 0; h < kItemHalves; ++h) {
      const int k = kItemHalves * T + h;
      const uint32_t slot = uint32_t(group_ring_slot(producer, k));
      ring_mbar_wait(ring.empty_s + slot * 8, ring_parity(k) ^ 1u);
      const uint32_t full = ring.full_s + slot * 8;
      mbar_arrive_expect_tx(full, kRingSlotBytes);
      const size_t item_index = size_t(h * kRingGroups + producer);
      const uint8_t* src = a.pages + size_t(u0) * kUnitBytes + item_index * kRingSlotBytes;
      const uint32_t dst = ring.ring_s + slot * kRingSlotBytes;
      bulk_g2s_hint(dst, src, kRingSlotBytes, full, policy);
    }
  }
  const int task = tail_task(cta);
  if (task >= 0) {
    const int unit = kBaseUnits + (task >> 1), row_half = task & 1;
#pragma unroll
    for (int h = 0; h < kTailItems; ++h) {
      const int k = kItemHalves * kBaseTilesPerCta + h;
      const uint32_t slot = uint32_t(group_ring_slot(producer, k));
      ring_mbar_wait(ring.empty_s + slot * 8, ring_parity(k) ^ 1u);
      const uint32_t full = ring.full_s + slot * 8;
      mbar_arrive_expect_tx(full, kTailGroupItemBytes);
      const size_t item_index = size_t(h * kRingGroups + producer);
      const uint8_t* src = a.pages + size_t(unit) * kUnitBytes + size_t(row_half) * kTailTaskBytes
                         + item_index * kTailGroupItemBytes;
      const uint32_t dst = ring.ring_s + slot * kRingSlotBytes;
      bulk_g2s_hint(dst, src, kTailGroupItemBytes, full, policy);
    }
  }
}

}  // namespace head
}  // namespace m3
