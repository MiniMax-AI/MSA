// Dense MLP persistent mega-kernel OP bodies (16 ranks, TP16 over F = contiguous slices).
//
// CTA roles (152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers; one role chain per CTA, roles disjoint):
//   NORM   CTAs 0..7        token t = cta: z = RN(attn_out + residual), residual_out = B(z), n = Norm(z), Qmx(n) -> arena kXq
//   GU     CTAs 8..119      tile = cta - 8 (8 gate + 8 up channels x all 8 tokens, K = 7168 in 4 pages): FP32 fold, ONE BF16 at
//                           gu, SwiGLU-OAI in FP32, ONE BF16 at a -> arena kAct[tok][8 tile + ch]
//   DOWN   CTAs 8..119      item = cta - 8: output rows [64 item, +64) over the local K = F_r (2 pages): Qmx(a) staged from
//                           kAct, FP32 QMMA fold, Tb_r = B(T_r) -> eight aligned BF16 octets and one sign/epoch word per token
//   OWNER  CTAs 120..151 and completed NORM CTAs: five column shards, ascending-rank FP32 sum -> BF16 hidden and output
//                           followed by lossless paired hidden/output all-gather (56 octets in each plane)
//   TAIL   completed DOWN CTAs 8..39: four shards per token, two independently validated payloads per thread
//
// Producer sequence: four GU pages in immutable single-use slots, then two DOWN pages in retired xq storage.
// The DOWN issues wait only for the eight-warps xq reader-retirement guard; weights remain immutable per state.
//
// Counters (arena, monotonic, target = arrivals x epoch): kCntNorm (8 arrivals: xq rows + scales + residual_out published),
// kCntGu (112 arrivals: activation channels published). Records (16 B, epoch-tagged, st/ld.relaxed.sys.b128):
//   inbox1 uses separate aligned payload and metadata planes: rs_octet_slot / rs_octet_metadata.
//   inbox2 uses ag_octet_slot: two 896-byte payload planes and seven b64 sign/epoch words in a 2048-byte home.
// Two-deep parity banks (epoch & 1): a rank reaches epoch e+2 only after completing e+1, which needs every other rank's
// epoch-(e+1) records, which those ranks publish only after finishing epoch e (stream order) -> the parity-(e & 1) slots
// are never overwritten before their epoch-e readers are done.
#pragma once
#include "m3_sync.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "dense_mlp_ag.cuh"

namespace m3 {
namespace dense {

// ---- CTA role map -----------------------------------------------------------------------------------------------
constexpr int kNormCtas = kQ;                                   // CTAs 0..7
constexpr int kWorkCtaBase = kNormCtas;                         // 8
constexpr int kGuCtas = kGuTiles;                               // 112 (F_r / 8)
constexpr int kWorkCtas = kGuCtas > kDownCtas ? kGuCtas : kDownCtas;   // 112
constexpr int kOwnerCtaBase = kWorkCtaBase + kWorkCtas;         // 120
constexpr int kOwnerShards = 5;                               // NORM CTAs 0..7 (shard 1) and CTAs 120..151 (shards 0, 2, 3, 4)
constexpr int kOwnerGroupsPerShard = (kCprimePerOwner + kOwnerShards - 1) / kOwnerShards;
constexpr int kTailShards = 4;
constexpr int kIdleCtaBase = kGrid;                           // no CTA beyond the role map: every CTA has a consumer role
static_assert(kOwnerShards == 5 && kCprimePerOwner == 7 && kOwnerCtaBase + 4 * kQ == kGrid,
              "NORM plus four dedicated OWNER roles partition all seven column groups");
static_assert(kIdleCtaBase <= kGrid, "role map fits the 152-CTA grid");
static_assert(kTailShards * kConsumerThreads >= kAgOctetRecords * (kWorld - 1), "one remote record per receive thread");
static_assert(kTailShards * kQ <= kDownCtas, "every early TAIL CTA completes DOWN before receiving");
__host__ __device__ constexpr bool is_norm_cta(int cta) { return cta < kNormCtas; }
__host__ __device__ constexpr bool is_gu_cta(int cta) { return cta >= kWorkCtaBase && cta < kWorkCtaBase + kGuCtas; }
__host__ __device__ constexpr bool is_down_cta(int cta) { return cta >= kWorkCtaBase && cta < kWorkCtaBase + kDownCtas; }
__host__ __device__ constexpr bool is_owner_cta(int cta) { return cta >= kOwnerCtaBase && cta < kGrid; }

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top) -----------------------------
constexpr uint32_t kXqOff        = 0;                                     // four page-major GU B operand images
constexpr uint32_t kXqStride     = kGuPageK + 16;                         // 1808: preserve the 16-byte row bank spread
constexpr uint32_t kXqScaleOff   = uint32_t(kQ) * kXqStride;              // 14464 within each page: u16 [56][8]
constexpr uint32_t kXqPageBytes  = kXqScaleOff + uint32_t(kGuPageGroups) * kQ * 2; // 15360
constexpr uint32_t kFoldOff      = kXqOff + uint32_t(kGuPages) * kXqPageBytes; // 61440: f32 [8][8][32]
constexpr uint32_t kFoldBytes    = uint32_t(kConsumerWarps) * kQ * kDownRowsPerPage * 4;   // 8192
constexpr uint32_t kActOff       = kFoldOff + kFoldBytes;                 // 69632: e4m3 Qmx(a) rows [kQ][kActStride] (Down B operand)
constexpr uint32_t kActStride    = kDenseFr + 16;                         // 912
constexpr uint32_t kActScaleOff  = kActOff + uint32_t(kQ) * kActStride;   // 76928: u16 [kDenseFrGroups][kQ] a scales as BF16 bits
constexpr uint32_t kXsRawOff     = kActScaleOff + uint32_t(kDenseFrGroups) * kQ * 2;   // 77376: 1792 B reserved (no readers or writers)
constexpr uint32_t kDownOutOff   = kXsRawOff + uint32_t(kQ) * kG;         // 79168: u16 [kQ][64] BF16 Tb rows of this Down CTA
constexpr uint32_t kRecWordsOff  = kDownOutOff + uint32_t(kQ) * kDownRowsPerCta * 2;   // 80192: u32 [224] dense OWNER hidden row
constexpr uint32_t kScratchBytes = 82432;                                 // ring base (128-B aligned)
static_assert(kXqPageBytes == arena::kXqPageStride && (kXqPageBytes & 127u) == 0,
              "arena and shared operand pages have identical aligned layouts");
static_assert((kRecWordsOff & 15u) == 0 && kRecWordsOff + kOwnerRows * 2 <= kScratchBytes, "dense hidden octets fit and align");
static_assert(kRecWordsOff + kOwnerRows * 4 <= kScratchBytes, "hidden/output OWNER staging is disjoint from the ring");
static_assert(kFoldOff + kFoldBytes <= kRecWordsOff, "GU/DOWN fold bank is disjoint from both OWNER staging rows");
static_assert((kXqStride & 15) == 0 && (kXsRawOff & 15) == 0 && (kActOff & 15) == 0 && (kActStride & 15) == 0 &&
              (uint32_t(kQ) * kG) % 16 == 0 && (kH % 16) == 0, "bulk-copy destinations and staged rows are 16-B aligned");
// NORM CTAs stage their three BF16 rows in the (never used there) xq region.
constexpr uint32_t kNormXOff     = 0;                                     // bf16 attn_out row (14336 B)
constexpr uint32_t kNormResOff   = uint32_t(kH) * 2;                      // bf16 residual row, rewritten in place as residual_out
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4;                      // bf16 norm weight
constexpr uint32_t kNormRedOff   = uint32_t(kH) * 6;                      // f32 [96]: warp sum-of-squares partials [0..7], rs at [64]
static_assert(kNormRedOff + 96 * 4 <= kScratchBytes, "NORM scratch fits");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;             // 200704
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");

// ---- six single-use weight pages; DOWN borrows the xq image after all readers cache it ---------------------------
struct Ring {
  uint32_t ring_s;    // shared address of slot 0
  uint32_t full_s;    // full[0]  (full[s] = full_s + 8 s)
  uint32_t operand_s; // retired xq image houses the two single-use DOWN pages
  uint32_t retired_s;// all eight warps cached every xq payload/scale operand
};
constexpr uint32_t kDownLeaseStride = 30720;
static_assert(kGuPages == 4 && kDownPagesPerCta == 2 && 2 * kDownLeaseStride <= kFoldOff,
              "two disjoint DOWN leases fit wholly in retired xq storage");
static_assert(kDownPageBytes <= kDownLeaseStride && 2 * kRingSlots >= kGuPages + kDownPagesPerCta + 1,
              "six full guards and one xq reader-retirement guard fit static barrier storage");
static_assert(kGuCtas == kDownCtas && kWorkCtas == kGuCtas,
              "every weight producer and consumer executes four GU pages followed by two DOWN pages");
// Acquire-qualified parity wait with a suspend hint.
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}"
               :: "r"(bar), "r"(parity) : "memory");
}
// Six full guards and one reader-retirement guard, initialized by producer warp8 lanes0..6 before entry sync.
__device__ __forceinline__ void ring_init_barriers(uint64_t* bars) {
  const int lane = int(threadIdx.x) - kConsumerThreads;
  if (lane >= 0 && lane < kGuPages + kDownPagesPerCta) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_fence_init();
  }
  if (lane == kGuPages + kDownPagesPerCta) {
    mbar_init(smem_u32(bars + lane), kConsumerWarps);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t* smem, uint64_t* bars) {
  return Ring{smem_u32(smem + kRingOff), smem_u32(bars), smem_u32(smem + kXqOff),
              smem_u32(bars + kGuPages + kDownPagesPerCta)};
}
struct RingConsumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    ring_mbar_wait(ring.full_s + item * 8, 0);
    return item < kGuPages ? ring.ring_s + item * kRingSlotBytes
                          : ring.operand_s + (item - kGuPages) * kDownLeaseStride;
  }
  // Single-use leases never need an EMPTY arrival.
  __device__ __forceinline__ void release(int lane) {
    // No byte is reused by a later weight page in this invocation.
    ++item;
  }
};
struct RingProducer {   // executed by ONE thread (producer warp 8 lane 0)
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void* src, uint32_t bytes) {
    if (item == kGuPages) ring_mbar_wait(ring.retired_s, 0);
    const uint32_t full = ring.full_s + item * 8;
    const uint32_t dst = item < kGuPages ? ring.ring_s + item * kRingSlotBytes
                                        : ring.operand_s + (item - kGuPages) * kDownLeaseStride;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(dst, src, bytes, full, policy);
    ++item;
  }
};

// Cross-proxy fence for global memory: the generic-proxy visibility acquired by a counter spin is handed to this
// thread's subsequent async-proxy (cp.async.bulk) reads of the same global bytes.
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

// Two raw UE8M0 bytes -> packed BF16 bits of the exact powers of two 2^(e-127) (byte 0 -> 2^-127 = 0x0040, a BF16
// subnormal; FTZ is off in this build so the FP32 multiply by it is exact). Blackwell PTX 8.6 conversion.
__device__ __forceinline__ uint32_t ue8m0_pair_to_bf16x2(uint32_t v) {
  uint32_t out;
  const uint16_t packed = uint16_t(v);
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
  return out;
}
__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) { return e ? (e << 7) : 0x0040u; }

// One MXFP8 QMMA step of this lane: run += D(A) . D(B) over one 32-group with the two exact power-of-two scales
// (zero-C m16n8k32 e4m3 MMA, then fmaf(d, sa * sb, run); sa * sb is exact).
__device__ __forceinline__ void mx_accumulate(const uint4& a, uint32_t sw_bf16x2, uint32_t b0, uint32_t b1, uint32_t sb_bf16x2,
                                              float (&run)[4]) {
  float d[4];
  qmma_zero(d, a, b0, b1);
  const float sa_lo = __uint_as_float(sw_bf16x2 << 16), sa_hi = __uint_as_float(sw_bf16x2 & 0xffff0000u);
  const float sb_lo = __uint_as_float(sb_bf16x2 << 16), sb_hi = __uint_as_float(sb_bf16x2 & 0xffff0000u);
  run[0] = fmaf(d[0], sa_lo * sb_lo, run[0]);
  run[1] = fmaf(d[1], sa_lo * sb_hi, run[1]);
  run[2] = fmaf(d[2], sa_hi * sb_lo, run[2]);
  run[3] = fmaf(d[3], sa_hi * sb_hi, run[3]);
}

// Qmx of one 32-group of BF16 values held as four uint4 (one thread): e = clamp(ceil(log2(amax / 448)), -127,
// 127) from the exact BF16 amax; payload = E4M3_rn_sat(v * 2^-e); the zero group (amax <= 448 * 2^-127, e == -127) carries
// scale byte 0 AND an all-zero payload (inclusive zero-group flush). The scale is stored as the exact
// BF16 bits of 2^(byte - 127) for the QMMA B-scale loads.
__device__ __forceinline__ void qmx_group32(const uint4 (&v)[4], uint8_t* payload, uint16_t* scale_bf16) {
  float f[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = (p01 | (p23 << 16)) & mask;
  }
  uint4* dst = reinterpret_cast<uint4*>(payload);
  dst[0] = make_uint4(words[0], words[1], words[2], words[3]);
  dst[1] = make_uint4(words[4], words[5], words[6], words[7]);
  *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

// ---- NORM: CTA t, consumer warps (224 active threads = one 32-group each) -----------------------------------------
// z = RN(FP32(attn_out) + FP32(residual)); residual_out = B(z) (exact); mean = sum z^2 / H in FP32 (fixed association:
// per-thread 4 accumulators -> warp xor tree -> 7 warp partials -> 32-lane shfl_down tree, * RN(1/H)); rs = rsqrtf(mean +
// eps) refined by one FP64 Newton step and rounded once to FP32 (the x^-1/2 point); n = B(RN(RN(z * rs) * RN(1 + g)));
// Qmx(n) -> the four page-major operand images of arena kXq (padded payload rows, scales as BF16 bits).
// The three BF16 input rows were staged by the producer thread at kernel entry (nin_bar_s + 0 / 8 / 16).
__device__ __forceinline__ void norm_token(const DenseMlpArgs& a, uint8_t* arena, uint32_t epoch, int t, uint8_t* smem,
                                           int tid, int lane, int warp, uint32_t nin_bar_s) {
  float* red = reinterpret_cast<float*>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int g = tid;
  float z[32];
  float zsq[4] = {0.f, 0.f, 0.f, 0.f};
  mbar_wait(nin_bar_s, 0);                                  // BF16 attn_out row
  mbar_wait(nin_bar_s + 8, 0);                              // residual row
  if (active) {
    const uint4* xv = reinterpret_cast<const uint4*>(smem + kNormXOff + g * 64);
    const uint4* rv = reinterpret_cast<const uint4*>(smem + kNormResOff + g * 64);
    uint4* ro = reinterpret_cast<uint4*>(smem + kNormResOff + g * 64);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 x = xv[i], r = rv[i];
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[8 * i + 2 * j]     = __fadd_rn(bf16_lo(xw[j]), bf16_lo(rw[j]));
        z[8 * i + 2 * j + 1] = __fadd_rn(bf16_hi(xw[j]), bf16_hi(rw[j]));
        zsq[j] = __fadd_rn(zsq[j], __fmul_rn(z[8 * i + 2 * j], z[8 * i + 2 * j]));
        zsq[j] = __fadd_rn(zsq[j], __fmul_rn(z[8 * i + 2 * j + 1], z[8 * i + 2 * j + 1]));
      }
      ro[i] = make_uint4(pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
                         pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
    }
    fence_proxy_async();                                    // each residual-row writer orders its generic stores before the later bulk read
  }
  if (active) {
    float ss = __fadd_rn(__fadd_rn(zsq[0], zsq[1]), __fadd_rn(zsq[2], zsq[3]));
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    named_sync(3, kG);                                      // the seven active warps
    if (warp == 0) {
      if (lane == 0) {
        // Every residual writer fenced before named_sync(3,kG). This range
        // is now immutable while statistics and Qmx(n) continue in other bytes.
        fence_proxy_async();
        bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff), kH * 2);
      }
      const float v = lane < kG / 32 ? red[lane] : 0.f;
      const float mean = torch_tree_mean<kH>(v, lane);
      if (lane == 0) {
        const float variance = __fadd_rn(mean, kRmsNormEps);
        double rs = double(rsqrtf(variance));
        if (isfinite(variance))
          rs = fma(rs, fma(-0.5 * double(variance), rs * rs, 0.5), rs);
        red[64] = __double2float_rn(rs);
      }
    }
  }
  consumer_sync();
  const float rs = red[64];
  mbar_wait(nin_bar_s + 16, 0);                             // gamma row, off the statistic path
  if (active) {
    const uint4* gg = reinterpret_cast<const uint4*>(smem + kNormGammaOff + g * 64);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 gv = gg[i];
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j], rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float n1 = __fmul_rn(__fmul_rn(z[8 * i + 2 * j + 1], rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        const uint32_t nw = pack_bf16x2(n0, n1);           // ONE BF16 at n
        z[8 * i + 2 * j] = bf16_lo(nw);
        z[8 * i + 2 * j + 1] = bf16_hi(nw);
        amax = fmaxf(amax, fmaxf(fabsf(z[8 * i + 2 * j]), fabsf(z[8 * i + 2 * j + 1])));
      }
    }
    // Qmx(n) of this group: exact exponent from the BF16 amax, E4M3 RN-sat payload, zero-group flush.
    const int e = mx_exponent_bf16_value(amax);
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(z[4 * j], mul), __fmul_rn(z[4 * j + 1], mul));
      const uint32_t p23 = e4m3x2_from_f32(__fmul_rn(z[4 * j + 2], mul), __fmul_rn(z[4 * j + 3], mul));
      words[j] = (p01 | (p23 << 16)) & mask;
    }
    const int page = g / kGuPageGroups, pg = g % kGuPageGroups;
    uint8_t* image = arena + arena::kXq + size_t(page) * kXqPageBytes;
    uint4* xq = reinterpret_cast<uint4*>(image + size_t(t) * kXqStride + pg * 32);
    xq[0] = make_uint4(words[0], words[1], words[2], words[3]);
    xq[1] = make_uint4(words[4], words[5], words[6], words[7]);
    reinterpret_cast<uint16_t*>(image + kXqScaleOff)[size_t(pg) * kQ + t] =
        uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
    if (pg == 0)
      *reinterpret_cast<uint4*>(image + size_t(t) * kXqStride + kGuPageK) = make_uint4(0u, 0u, 0u, 0u);
  }
  consumer_sync();                                          // every xq store and the staged residual_out row are complete
  if (tid == 0) {
    bulk_s2g_wait();                                        // residual_out row complete before the release
    Counter::at(arena, kCntNorm).arrive(0, true);           // red.release.gpu: xq row t + scales + residual_out row t visible
  }
}

// ---- GU B operand staging: service warp9 copies four separately guarded payload/scale pages after NORM ------------------
__device__ __forceinline__ void stage_xq(uint8_t* arena, uint8_t* smem, uint32_t xq_bar_s, int tid, uint32_t epoch) {
  static_assert(kConsumerThreads + 32 < kBlock, "dedicated xq producer warp is resident within this CTA");
  if (tid == 0) {
    Counter::at(arena, kCntNorm).spin(uint32_t(kQ) * epoch);   // relaxed poll + fence.acquire.gpu
    fence_proxy_async_global();
    static_assert(kGuPages * kGuPageK == kH && kGuPageGroups * 32 == kGuPageK,
                  "four disjoint operand pages exactly match the weight K pages");
#pragma unroll
    for (int p = 0; p < kGuPages; ++p) {
      const uint32_t bar = xq_bar_s + p * 8;
      mbar_arrive_expect_tx(bar, kXqPageBytes);
      bulk_g2s(smem_u32(smem + kXqOff + p * kXqPageBytes),
               arena + arena::kXq + size_t(p) * kXqPageBytes, kXqPageBytes, bar);
    }
  }
  // GU waits for each exact page before its first operand read. Later-page
  // transactions write disjoint bytes and may overlap earlier-page arithmetic.
}

// ---- GU tile: 16 weight rows (8 gate + 8 up channels) x K = 7168 for all 8 tokens -------------------------------
// Warp w owns groups 7w..7w+6 of every page (56 groups per 1792-K page); 4 pages; FP32 fold of the 8 warp partials in
// fixed order (0 + p0 + ... + p7); gate / up rounded ONCE to BF16; a = B(RN(RN(g sigma(RN(1.702 g))) RN(u + 1))) with
// g = min(gate, 7), u = clamp(up, -7, 7) (FP32 chain, ONE BF16) -> arena kAct.
__device__ __forceinline__ void gate_up_tile(RingConsumer& cons, const DenseMlpArgs& a, uint8_t* arena, uint32_t epoch,
                                             int cta, uint8_t* smem, int tid, int lane, int warp, uint32_t xq_bar_s) {
  const int tile = cta - kWorkCtaBase;
  const uint32_t xq_s = smem_u32(smem + kXqOff), scl_s = smem_u32(smem + kXqScaleOff);
  float* fold = reinterpret_cast<float*>(smem + kFoldOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint32_t b0_cache[kGuPages][7], b1_cache[kGuPages][7], sb_cache[kGuPages][7];
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    mbar_wait(xq_bar_s + p * 8, 0);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int ag = warp * 7 + i;
      act_frag(xq_s + p * kXqPageBytes, kXqStride, uint32_t(ag) * 32u, lane,
               b0_cache[p][i], b1_cache[p][i]);
      sb_cache[p][i] = lds_u32(scl_s + p * kXqPageBytes + uint32_t(ag) * 16u + uint32_t(lane & 3) * 4u);
    }
  }
  __syncwarp();                                           // every lane's final xq LDS retires before its warp's arrival
  if (lane == 0) mbar_arrive(cons.ring.retired_s);
  float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t page_s = cons.acquire();
    uint4 afr[7];
    uint32_t sw[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int g = warp * 7 + i;
      afr[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      sw[i] = ue8m0_pair_to_bf16x2(lds_u16(page_s + kScaleOff + uint32_t(g) * 16u + uint32_t(lane >> 2) * 2u));
    }
    cons.release(lane);                                     // advance past this immutable single-use GU page
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      mx_accumulate(afr[i], sw[i], b0_cache[p][i], b1_cache[p][i], sb_cache[p][i], run);
    }
  }
  store_partial(fold, 16, warp, 0, lane, run);
  consumer_sync();
  if (tid < kQ * 8) {
    const int tok = tid / 8, ch = tid % 8;
    float gate = fold_partials(fold, 16, tok, ch);          // page rows 0..7 = gate channels 8 tile + ch
    float up = fold_partials(fold, 16, tok, ch + 8);        // page rows 8..15 = up channels 8 tile + ch
    gate = round_bf16(gate);                                // exactly ONE BF16 at gu
    up = round_bf16(up);
    const float gl = fminf(gate, 7.0f), ul = fminf(fmaxf(up, -7.0f), 7.0f);
    const float act = __fmul_rn(__fmul_rn(gl, sigmoid_f32(__fmul_rn(1.702f, gl))), __fadd_rn(ul, 1.0f));
    reinterpret_cast<uint16_t*>(arena + arena::kAct)[tok * kDenseFr + tile * 8 + ch] = f32_to_bf16_bits(act);   // ONE BF16 at a
  }
  consumer_sync();
  if (tid == 0) Counter::at(arena, kCntGu).arrive(0, true);
}

// ---- DOWN rows: output rows [64 item, +64) of this rank's partial over the LOCAL K = F_r, all 8 tokens -------------------
// Qmx(a) per 32-group of the local (= global) F index from the complete BF16 activation image; warp w: tile w >> 2 of the
// 32-row page, K quarter w & 3 (7 groups); fold of the four quarters in fixed order (0 + q0 + q1 + q2 + q3) = FP32 T_r;
// Tb_r = B(T_r) (ONE BF16 per rank partial); eight aligned octets and separate sign/epoch metadata per token.
__device__ __forceinline__ void down_rows(RingConsumer& cons, const DenseMlpArgs& a, uint8_t* arena, uint32_t epoch,
                                          int cta, uint8_t* smem, int tid, int lane, int warp) {
  const int item = cta - kWorkCtaBase;
  const int Y = item / kCprimePerOwner, cp = item % kCprimePerOwner;
  if (tid == 0) Counter::at(arena, kCntGu).spin(uint32_t(kGuTiles) * epoch);
  consumer_sync();                                        // all complete GU tiles are acquired before Qmx(a)
  if (tid < kQ * kDenseFrGroups) {
    const int tok = tid / kDenseFrGroups, g = tid % kDenseFrGroups;
    const uint4* src = reinterpret_cast<const uint4*>(arena + arena::kAct + (size_t(tok) * kDenseFr + g * 32) * 2);
    const uint4 v[4] = {src[0], src[1], src[2], src[3]};
    qmx_group32(v, smem + kActOff + tok * kActStride + g * 32,
                reinterpret_cast<uint16_t*>(smem + kActScaleOff) + g * kQ + tok);
  }
  consumer_sync();
  const int tile = warp >> 2, q = warp & 3;
  const uint32_t act_s = smem_u32(smem + kActOff), ascl_s = smem_u32(smem + kActScaleOff);
  uint32_t b0[kDownGroupsPerWarp], b1[kDownGroupsPerWarp], sb[kDownGroupsPerWarp];
#pragma unroll
  for (int i = 0; i < kDownGroupsPerWarp; ++i) {
    const int g = q * kDownGroupsPerWarp + i;
    act_frag(act_s, kActStride, uint32_t(g) * 32u, lane, b0[i], b1[i]);
    sb[i] = lds_u32(ascl_s + uint32_t(g) * 16u + uint32_t(lane & 3) * 4u);
  }
  float* fold = reinterpret_cast<float*>(smem + kFoldOff);
  uint16_t* out = reinterpret_cast<uint16_t*>(smem + kDownOutOff);   // [kQ][64] BF16 Tb rows
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDenseFrGroups);
#pragma unroll 1
  for (int p = 0; p < kDownPagesPerCta; ++p) {
    const uint32_t page_s = cons.acquire();
    uint4 afr[kDownGroupsPerWarp];
    uint32_t sw[kDownGroupsPerWarp];
#pragma unroll
    for (int i = 0; i < kDownGroupsPerWarp; ++i) {
      const int tg = tile * kDenseFrGroups + q * kDownGroupsPerWarp + i;
      afr[i] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
      sw[i] = ue8m0_pair_to_bf16x2(lds_u16(page_s + kScaleOff + uint32_t(tg) * 16u + uint32_t(lane >> 2) * 2u));
    }
    cons.release(lane);
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kDownGroupsPerWarp; ++i) mx_accumulate(afr[i], sw[i], b0[i], b1[i], sb[i], run);
    store_partial(fold, kDownRowsPerPage, warp, tile, lane, run);
    consumer_sync();
    {
      const int tok = tid / kDownRowsPerPage, row = tid % kDownRowsPerPage, tl = row / 16;
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = __fadd_rn(s, fold[(size_t(4 * tl + k) * kQ + tok) * kDownRowsPerPage + row]);
      out[tok * kDownRowsPerCta + p * kDownRowsPerPage + row] = f32_to_bf16_bits(s);   // Tb_r = B(T_r)
    }
    consumer_sync();                                        // fold bank reused by the next page; out rows complete
  }
  if (tid < kQ * kRsOctetsPerGroup) {
    const int tok = tid / kRsOctetsPerGroup, rec = tid % kRsOctetsPerGroup;
    const uint4 values = *reinterpret_cast<const uint4*>(out + tok * kDownRowsPerCta + rec * kAgOctetElems);
    const uint32_t signs = __ballot_sync(0xffffffffu, (values.w >> 31) != 0u);
    uint8_t* slot = a.peers[Y] + rs_octet_slot(epoch, a.rank, cp, tok);
    if (rec == 0) ag_meta_store(a.peers[Y] + rs_octet_metadata(epoch, a.rank, cp, tok), (signs >> (lane & 24)) & 255u, epoch);
    ag_octet_store(slot + size_t(rec) * 16, values, ag_octet_phase(epoch));
  }
}

// ---- OWNER: token t, this rank's 448 owned columns -------------------------------------------------------------
// Four lanes per octet each receive all sixteen sources and accumulate one BF16 pair in FP32.
// output = B(RN(FP32(hidden) + FP32(residual_out))); the BF16 hidden records go to the 15 peers (cyclic destination order).
template <int Shard>
__device__ __forceinline__ void owner_token(const DenseMlpArgs &a, uint8_t *arena, uint32_t epoch,
                                            int t, uint8_t *smem, int cta, int tid) {
  static_assert(Shard >= 0 && Shard < kOwnerShards, "OWNER shard in range");
  constexpr int first_group = Shard < 2 ? Shard * 2 : Shard + 2;
  constexpr int groups = Shard < 2 ? 2 : 1;
  constexpr int first_rec = first_group * kRsOctetsPerGroup;
  constexpr int rec_count = groups * kRsOctetsPerGroup;
  static_assert(first_rec + rec_count <= kRsOctetsPerOwner, "OWNER range is complete and in bounds");
  Counter::at(arena, kCntNorm).wait(tid, uint32_t(kQ) * epoch);   // residual_out row t of this rank (NORM CTA t)
  uint32_t* words = reinterpret_cast<uint32_t*>(smem + kRecWordsOff);   // [448 / 2] densely packed BF16 hidden pairs
  uint32_t* output_words = reinterpret_cast<uint32_t*>(smem + kRecWordsOff + kOwnerRows * 2);
  const int col0 = a.rank * kOwnerRows;
  if (tid < 4 * rec_count) {
    const int record = first_rec + (tid >> 2), pair = tid & 3;
    const int cp = record / kRsOctetsPerGroup, rec = record % kRsOctetsPerGroup;
    uint64_t lo[kWorld], hi[kWorld];
    rs_octets_poll16(arena + rs_octet_slot(epoch, 0, cp, t), arena + rs_octet_metadata(epoch, 0, cp, t), rec, epoch, lo, hi);
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      const uint64_t bits = pair < 2 ? lo[src] : hi[src];
      const uint32_t w = uint32_t(bits >> (32 * (pair & 1)));
      acc0 = __fadd_rn(acc0, bf16_lo(w));
      acc1 = __fadd_rn(acc1, bf16_hi(w));
    }
    const int local = record * kAgOctetElems + 2 * pair;
    const uint32_t hw = pack_bf16x2(acc0, acc1);            // ONE BF16 after the complete FP32 cross-rank sum
    words[local / 2] = hw;
    const size_t o = size_t(t) * kH + col0 + local;
    const uint32_t rw = *reinterpret_cast<const uint32_t*>(a.residual_out + o);
    *reinterpret_cast<uint32_t*>(a.hidden_states + o) = hw;
    const uint32_t ow = pack_bf16x2(__fadd_rn(bf16_lo(hw), bf16_lo(rw)), __fadd_rn(bf16_hi(hw), bf16_hi(rw)));
    *reinterpret_cast<uint32_t*>(a.output + o) = ow;         // output computed once, sent losslessly
    output_words[local / 2] = ow;
  }
  consumer_sync();
  constexpr int data_first = first_rec;
  constexpr int data_count = rec_count;
  static_assert(first_rec % kRsOctetsPerGroup == 0 && rec_count % kRsOctetsPerGroup == 0, "whole RS groups per OWNER shard");
  static_assert(data_count <= 32 && data_first + data_count <= kAgOctetRecords,
                "whole octet groups have exclusive sign words");
  if (tid < 32) {
    const bool sign = tid < data_count && ((words[(data_first + tid) * 4 + 3] >> 31) != 0u);
    const bool output_sign = tid < data_count && ((output_words[(data_first + tid) * 4 + 3] >> 31) != 0u);
    const uint32_t signs = __ballot_sync(0xffffffffu, sign);
    const uint32_t output_signs = __ballot_sync(0xffffffffu, output_sign);
    if (tid < groups * (kWorld - 1)) {
      const int group = tid / (kWorld - 1), remote = tid % (kWorld - 1);
      const int peer = (a.rank + 1 + remote) & (kWorld - 1);
      ag_meta_store(a.peers[peer] + ag_octet_slot(epoch, a.rank, t) + kAgOctetPayloadBytes + size_t(first_group + group) * 8,
                    ((signs >> (group * 8)) & 255u) | (((output_signs >> (group * 8)) & 255u) << 8), epoch);
    }
  }
  const uint32_t phase = ag_octet_phase(epoch);
  for (int i = tid; i < data_count * (kWorld - 1); i += kConsumerThreads) {
    const int remote = i / data_count, rec = data_first + i - remote * data_count;
    const int peer = (a.rank + 1 + remote) & (kWorld - 1);
    const uint4 values = *reinterpret_cast<const uint4*>(words + rec * 4);
    const uint4 outputs = *reinterpret_cast<const uint4*>(output_words + rec * 4);
    ag_octet_store(a.peers[peer] + ag_octet_slot(epoch, a.rank, t) + size_t(rec) * 16, values, phase);
    ag_octet_store(a.peers[peer] + ag_octet_slot(epoch, a.rank, t) + kAgHiddenBytes + size_t(rec) * 16, outputs, phase);
  }
}

// ---- TAIL: token t, the 15 remote owners' hidden slices -> hidden_states / output -------------------------------------------
__device__ __forceinline__ void tail_token(const DenseMlpArgs& a, uint8_t* arena, uint32_t epoch, int index, int cta, int tid) {
  const int t = index % kQ, shard = index / kQ;
  // Every caller completed DOWN. TAIL consumes only independently validated
  // hidden/output packets; the canonical OWNER already applied residual_out.
  uint16_t* hs = reinterpret_cast<uint16_t*>(a.hidden_states) + size_t(t) * kH;
  uint16_t* out = reinterpret_cast<uint16_t*>(a.output) + size_t(t) * kH;
  for (int i = shard * kConsumerThreads + tid; i < kAgOctetRecords * (kWorld - 1); i += kTailShards * kConsumerThreads) {
    const int remote = i / kAgOctetRecords, rec = i - remote * kAgOctetRecords;
    const int o = (a.rank - 1 - remote) & (kWorld - 1);     // inverse of the owners' cyclic publication order
    const AgPair packet = ag_octet_wait(arena + ag_octet_slot(epoch, o, t), rec, epoch);
    const uint4 values = packet.hidden;
    const uint32_t w[4] = {values.x, values.y, values.z, values.w};
    const uint32_t ow[4] = {packet.output.x, packet.output.y, packet.output.z, packet.output.w};
    const int col = o * kOwnerRows + kAgOctetElems * rec;
    uint32_t* hp = reinterpret_cast<uint32_t*>(hs + col);
    uint32_t* op = reinterpret_cast<uint32_t*>(out + col);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      hp[j] = w[j];
      op[j] = ow[j];
    }
  }
}

// ---- producer: the page sequence of CTA c (one thread) ---------------------------------------------------------------------
__device__ __forceinline__ void producer_main(RingProducer& prod, const DenseMlpArgs& a, int cta) {
  if (is_gu_cta(cta)) {
    const uint8_t* base = a.gu_pages + size_t(cta - kWorkCtaBase) * kGuPages * kGuPageBytes;
#pragma unroll 1
    for (int p = 0; p < kGuPages; ++p) prod.page(base + size_t(p) * kGuPageBytes, kGuPageBytes);
  }
  if (is_down_cta(cta)) {
    const uint8_t* base = a.down_pages + size_t(cta - kWorkCtaBase) * kDownPagesPerCta * kDownPageBytes;
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerCta; ++p) prod.page(base + size_t(p) * kDownPageBytes, kDownPageBytes);
  }
}

}  // namespace dense
}  // namespace m3
