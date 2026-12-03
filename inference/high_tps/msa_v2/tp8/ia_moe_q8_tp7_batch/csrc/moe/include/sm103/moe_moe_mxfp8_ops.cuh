#pragma once
// Operators and constants that the expert-major kernel shares with the token-parallel layer of the
// single-request module: the shared-memory layout, the NORM / quantisation / activation arithmetic,
// the tcgen05 and mma.sync helpers and the record formats of the arena.
#include "moe_m3_mma.cuh"
#include "moe_m3_quant.cuh"
#include "moe_m3_ring.cuh"

namespace m3moe {
namespace moe {

constexpr uint32_t kBigOff = 0;
constexpr uint32_t kActStride = kH + 16;
constexpr uint32_t kActScaleOff = kQCap * kActStride;
constexpr uint32_t kBigBytes = kActScaleOff + kG * kQCap * 2;
constexpr uint32_t kFoldOff = kBigOff + kBigBytes;
constexpr int kFoldRowsCap = 72; // shared GU: 4 tiles x 16 rows + 4 pad rows per (warp, token)
constexpr uint32_t kFoldBytes = kConsumerWarps * kQCap * kFoldRowsCap * 4;
constexpr uint32_t kRouteOff = kFoldOff + kFoldBytes;
constexpr uint32_t kRouteBytes = 2048;
constexpr uint32_t kRedOff = kRouteOff + kRouteBytes;
constexpr uint32_t kXsRawOff = kRedOff + 256;
constexpr uint32_t kScratchBytes = kXsRawOff + kQCap * kG;
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");
static_assert((kXsRawOff & 15) == 0 && (kQCap * kG) % 16 == 0 && (kActStride & 15) == 0,
              "bulk-copy destinations are 16-B aligned");

constexpr uint32_t kRouteKeyOff = uint32_t(kQCap) * kExperts * 4;
constexpr int kWarpRouteCandidates = kConsumerWarps * kTopExperts;
constexpr uint32_t kWarpRouteIdOff = kRouteKeyOff + kWarpRouteCandidates * 4;
static_assert(kWarpRouteCandidates == 32 && kWarpRouteIdOff + kWarpRouteCandidates * 4 <= kBigBytes,
              "one candidate per merge lane; the route scratch fits the big region");

constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4;
constexpr uint32_t kNormEnd = uint32_t(kH) * 6;
static_assert(kNormEnd <= kBigBytes, "NORM rows fit the big region");
static_assert(kG == kGuPages * kConsumerWarps * 7 &&
                  kActScaleOff + kGuPages * kConsumerWarps * 16 <= kFoldOff,
              "seven-scale padded panels fit the reserved scale region");
constexpr uint32_t kDownActStride = kMoeActQRowStride;

constexpr int kSharedDownFoldStride = kDownRowsPerPage + 4;
constexpr uint32_t kSharedDownHalfFloats = kQCap * kSharedDownFoldStride;
constexpr uint32_t kSharedDownFoldFloats = 2 * kSharedDownHalfFloats;
static_assert(2 * kSharedDownFoldFloats * 4 <= kFoldBytes, "two shared Down fold banks fit");
static_assert(kTokSlots * kOwnerRows * 4 <= kBigBytes, "OWNER component planes fit");

constexpr int kGuSlabTiles = kGuTilesPerExpert / 4;
constexpr int kRoutedDownPages = kDownPagesPerExpert / 4; // 64-row pages of one sibling group

__host__ __device__ constexpr bool down_spread_valid() {
  for (int g = 0; g < 4; ++g)
    for (int r = 0; r < kWorld; ++r) {
      uint32_t seen = 0u;
      bool local = false;
      for (int k = 0; k < kRoutedDownPages; ++k) {
        const int p = down_spread_page(g, r, k);
        if (p < 0 || p >= kDownPagesPerExpert || (p & 3) != g || ((seen >> (p >> 2)) & 1u) != 0u)
          return false;
        seen |= 1u << (p >> 2);
        if (local && p / kDownPagesPerSlice != r)
          return false;
        local = local || p / kDownPagesPerSlice == r;
      }
      if (!local || seen != (1u << kRoutedDownPages) - 1u)
        return false;
    }
  return true;
}
static_assert(kRoutedDownPages == 28 && kDownPagesPerSlice == 14 && kDownPagesPerExpert == 112,
              "28 spread pages per sibling over 8 x 14 owner pages");
static_assert(down_spread_valid() && down_spread_page(0, 0, 0) == 16 &&
                  down_spread_page(0, 0, 23) == 108 && down_spread_page(0, 0, 24) == 0 &&
                  down_spread_page(0, 0, 27) == 12 && down_spread_page(3, 7, 0) == 3 &&
                  down_spread_page(3, 7, 27) == 111 && down_spread_page(1, 3, 0) == 57 &&
                  down_spread_page(1, 3, 27) == 53 && down_spread_page(2, 7, 0) == 2 &&
                  down_spread_page(2, 7, 27) == 110,
              "spread order: a permutation of the sibling's pages, owners rank + 1 .. rank - 1, "
              "local block last");

__host__ __device__ constexpr int finalize_rec0(int part) { return part * kMoeAgPacketRecPerPage; }

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ uint32_t ue8m0_pair_to_bf16x2(uint32_t v) {
  uint32_t out;
  const uint16_t packed = uint16_t(v);
  asm volatile("cvt.rn.bf16x2.ue8m0x2 %0, %1;" : "=r"(out) : "h"(packed));
  return out;
}
__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) {
  return e ? (e << 7) : 0x0040u;
}

__device__ __forceinline__ int mx_exponent_f32_value(float amax) {
  const uint32_t b = __float_as_uint(amax);
  const int be = int((b >> 23) & 0xffu);
  const uint32_t m = b & 0x7fffffu;
  if (be < 8 || (be == 8 && m <= 0x600000u))
    return -127;
  const int e = (be - 127) - 8 + int(m > 0x600000u);
  return e > 127 ? 127 : e;
}

constexpr int kNormRsReps = arena::kNormRsReps;
__device__ __forceinline__ size_t norm_rs_off(int t, int rep) { return arena::norm_rs_off(t, rep); }
__device__ __forceinline__ void publish_norm_factor(uint8_t *arena, int t, float rs,
                                                    uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(rs)) | (uint64_t(epoch) << 32);
#pragma unroll
  for (int r = 0; r < kNormRsReps; ++r) {
    auto *dst = reinterpret_cast<uint64_t *>(arena + norm_rs_off(t, r));
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
  }
}

// z = x + r of bf16 words j, j + 1 (lo halves, hi halves as f32x2) and their squares; accumulators
// s0 (word j), s1 (word j + 1) each still take (s + lo^2) + hi^2 in order (scalar __fadd_rn /
// __fmul_rn values, no FTZ).
__device__ __forceinline__ void norm_sum_sq_quad(uint32_t xa, uint32_t xb, uint32_t ra, uint32_t rb,
                                                 float &z0, float &z1, float &z2, float &z3,
                                                 float &s0, float &s1) {
  asm("{ .reg .b64 vxl, vxh, vrl, vrh, vzl, vzh, vql, vqh, vs;\n"
      "  mov.b64 vxl, {%6, %7};\n"
      "  mov.b64 vxh, {%8, %9};\n"
      "  mov.b64 vrl, {%10, %11};\n"
      "  mov.b64 vrh, {%12, %13};\n"
      "  add.rn.f32x2 vzl, vxl, vrl;\n"
      "  add.rn.f32x2 vzh, vxh, vrh;\n"
      "  mul.rn.f32x2 vql, vzl, vzl;\n"
      "  mul.rn.f32x2 vqh, vzh, vzh;\n"
      "  mov.b64 vs, {%4, %5};\n"
      "  add.rn.f32x2 vs, vs, vql;\n"
      "  add.rn.f32x2 vs, vs, vqh;\n"
      "  mov.b64 {%4, %5}, vs;\n"
      "  mov.b64 {%0, %2}, vzl;\n"
      "  mov.b64 {%1, %3}, vzh;\n"
      "}"
      : "=f"(z0), "=f"(z1), "=f"(z2), "=f"(z3), "+f"(s0), "+f"(s1)
      : "f"(bf16_lo(xa)), "f"(bf16_lo(xb)), "f"(bf16_hi(xa)), "f"(bf16_hi(xb)), "f"(bf16_lo(ra)),
        "f"(bf16_lo(rb)), "f"(bf16_hi(ra)), "f"(bf16_hi(rb)));
}

// NVFP4 activation quantization (per-row FP32 scale s = amax / 2688; block scale SF =
// E4M3_RNE_satfinite(blk_amax / 6 / s) per 16; code = E2M1_RNE_satfinite(v / (SF s))), evaluated
// with these exact FP32 operations: inv_s = min(RN(1 / s), FLT_MAX) (0 when s = 0), SF =
// E4M3(RN(RN(blk_amax * RN(1/6)) * inv_s)) (0 when blk_amax = 0), out = min(RN(1 / RN(SF * s)),
// FLT_MAX) (0 when SF = 0), code = E2M1(RN(v * out)).
constexpr float kInvNvfp4Range = 1.0f / 2688.0f;
constexpr float kInvE2m1Max = 1.0f / 6.0f;
__device__ __forceinline__ float nvfp4_row_scale(float amax) {
  return __fmul_rn(amax, kInvNvfp4Range);
}
__device__ __forceinline__ float nvfp4_inv_row_scale(float s) {
  return s > 0.f ? fminf(__frcp_rn(s), 3.4028234663852886e38f) : 0.f;
}
__device__ __forceinline__ uint32_t nvfp4_block_scale(float bmax, float inv_s) {
  return bmax > 0.f ? e4m3_from_f32(__fmul_rn(__fmul_rn(bmax, kInvE2m1Max), inv_s)) : 0u;
}
__device__ __forceinline__ float nvfp4_code_mul(uint32_t sf, float s) {
  const float v = __fmul_rn(e4m3_to_f32(sf), s);
  return v > 0.f ? fminf(__frcp_rn(v), 3.4028234663852886e38f) : 0.f;
}
__device__ __forceinline__ float nvfp4_rcp(float x) {
  float inv;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(x));
  return inv;
}

__device__ __forceinline__ uint32_t nvfp4_static_sf(float bmax, float gs, float &mul) {
  const uint32_t sf = e4m3_from_f32(__fmul_rn(gs, __fmul_rn(bmax, nvfp4_rcp(6.f))));
  mul = sf ? nvfp4_rcp(__fmul_rn(e4m3_to_f32(sf), nvfp4_rcp(gs))) : 0.f;
  return sf;
}

// Eight consecutive values (one half of a 16-block) -> four code bytes as one word.
__device__ __forceinline__ uint32_t nvfp4_codes8(const float *v, float mul) {
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    w |= e2m1x2_from_f32_rne(__fmul_rn(v[2 * j], mul), __fmul_rn(v[2 * j + 1], mul)) << (8 * j);
  return w;
}

__device__ __forceinline__ void router_record_store(uint64_t *dst, float value, uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(value)) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
}

__device__ __forceinline__ void router_record_load_pair(const uint64_t *src, uint64_t &r0,
                                                        uint64_t &r1) {
  asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
               : "=l"(r0), "=l"(r1)
               : "l"(src)
               : "memory");
}

__device__ __forceinline__ void router_store_partial(float *buf, int warp, int lane,
                                                     const float (&acc)[4]) {
  static_assert(kQ == 8 && kRouterTileExperts == 16, "router fold shape");
  const int c = lane & 3, g = lane >> 2;
  const int o = (32 * c + g) ^ (8 * c);
  float *dst = buf + warp * 128;
  dst[o] = acc[0];
  dst[o ^ 16] = acc[1];
  dst[o ^ 8] = acc[2];
  dst[o ^ 24] = acc[3];
}
__device__ __forceinline__ float router_fold_partial(const float *buf, int token, int expert) {
  const int o = (16 * token + expert) ^ (8 * (token >> 1));
  static_assert(kConsumerWarps == 8, "eight warp partials");
  float p[kConsumerWarps];
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    p[w] = buf[w * 128 + o];
  return __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])),
                   __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
}

__device__ __forceinline__ uint32_t mono_key(float v) {
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

template <bool Shared>
__device__ __forceinline__ void gu_cache(uint32_t act_s, uint32_t scl_s, int warp, int lane,
                                         uint32_t (&b0)[kGuPages][7], uint32_t (&b1)[kGuPages][7],
                                         uint32_t (&sb)[kGuPages][7]) {
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    uint4 packed_scales;
    if constexpr (!Shared)
      packed_scales = lds_128(scl_s + uint32_t(p * kConsumerWarps + warp) * 16u);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int ag = p * kGuPageGroups + warp * 7 + i;
      if constexpr (Shared) {
        const uint2 pair = lds_64(act_s + uint32_t(lane >> 2) * kActStride + uint32_t(ag) * 32u +
                                  uint32_t(lane & 3) * 8u);
        b0[p][i] = pair.x;
        b1[p][i] = pair.y;
        sb[p][i] = lds_u32(scl_s + uint32_t(ag) * 16u + uint32_t(lane & 3) * 4u);
      } else {
        const uint2 pair = lds_64(act_s + uint32_t(ag) * 32u + uint32_t(lane & 3) * 8u);
        b0[p][i] = pair.x;
        b1[p][i] = pair.y;
        const uint32_t words[4] = {packed_scales.x, packed_scales.y, packed_scales.z,
                                   packed_scales.w};
        sb[p][i] = ((words[i / 2] >> (16 * (i & 1))) & 0xffffu) << 16;
      }
    }
  }
}

__device__ __forceinline__ void scaled_accumulate_pair(float &r0, float &r1, float d0, float d1,
                                                       float sa0, float sa1, float sx) {
  asm volatile("{\n"
               " .reg .b64 vr, vd, vs, vx;\n"
               " mov.b64 vr, {%0, %1};\n"
               " mov.b64 vd, {%2, %3};\n"
               " mov.b64 vs, {%4, %5};\n"
               " mov.b64 vx, {%6, %6};\n"
               " mul.rn.f32x2 vs, vs, vx;\n"
               " fma.rn.f32x2 vr, vd, vs, vr;\n"
               " mov.b64 {%0, %1}, vr;\n"
               "}"
               : "+f"(r0), "+f"(r1)
               : "f"(d0), "f"(d1), "f"(sa0), "f"(sa1), "f"(sx));
}

static_assert(kGuPageGroups == 7 * kConsumerWarps && routed_gu_scale_offset(7, 0) == 112 &&
                  routed_gu_scale_offset(4, 0) == 64 && routed_gu_scale_offset(6, 0) == 96,
              "GU panel reader offsets match the packer");

__device__ __forceinline__ void routed_act_store(void *dst, float x, float y, float z,
                                                 uint32_t epoch) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile(
      "{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.gpu.global.b128 [%0], r; }" ::"l"(dst),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void routed_act_load(const void *src, uint32_t epoch, float &x, float &y,
                                                float &z) {
  uint64_t lo, hi;
  do {
    asm volatile("{ .reg .b128 r; ld.relaxed.gpu.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
                 : "=l"(lo), "=l"(hi)
                 : "l"(src)
                 : "memory");
  } while (uint32_t(hi >> 32) != epoch);
  x = __uint_as_float(uint32_t(lo));
  y = __uint_as_float(uint32_t(lo >> 32));
  z = __uint_as_float(uint32_t(hi));
}

// The gated activation of the GU epilogue: act = gate x sigmoid(1.702 gate) x (up + 1), gate / up
// rounded to BF16 and clamped first.
__device__ __forceinline__ float gu_activation(float gate, float up) {
  gate = round_bf16(gate);
  up = round_bf16(up);
  const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
  const float t_u = __fadd_rn(u, 1.0f);
  return __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
}

// ---- tcgen05 helpers of the NVFP4 routed GU / Down units ----------------------------------------
constexpr uint32_t kTcSfaBank = 2u * kGuTcGroups * 4u; // 32: SFA columns per ring slot (20 used)
constexpr uint32_t kTcCols = 512;                                             // the whole TMEM
constexpr uint32_t kGuT0Lbo = 128u * 16u;               // 2048: tile-0 K32 column stride
constexpr uint32_t kGuRemOff = 8u * kGuT0Lbo;           // 16384: remainder tile of the page
// No-swizzle K-major smem matrix descriptor: start address, LBO (adjacent core matrices along K)
// and SBO (adjacent 8-row core-matrix groups along M / N) in 16-B units; bit 46 = version 1.
__device__ __forceinline__ uint64_t tc_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo & 0x3FFFFu) >> 4) << 16) |
         (uint64_t((sbo & 0x3FFFFu) >> 4) << 32) | (uint64_t(1) << 46);
}
// The pair that orders tcgen05 accesses across a bar.sync or mbarrier hand-off between threads.
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
// The mbarrier (count 1) completes its phase when every tcgen05 async op issued so far by this
// thread has completed.
__device__ __forceinline__ void tc_commit(uint32_t bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar)
      : "memory");
}
// 16 scale words of this warp's lane quarter at the even columns taddr, taddr + 2, .., taddr + 30;
// the odd columns are written zero. Every SFB address the MMAs take is an even column of this
// layout (the routed Down unit's SFB bank, kDnSfbCol + 2 k).
__device__ __forceinline__ void tc_st_sfb16(uint32_t taddr, const uint32_t *sf) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%17,%2,%17,%3,%17,%4,%17,%5,%17,%6,%17,%7,%17,%8,%17,"
               "%9,%17,%10,%17,%11,%17,%12,%17,%13,%17,%14,%17,%15,%17,%16,%17};" ::"r"(taddr),
               "r"(sf[0]), "r"(sf[1]), "r"(sf[2]), "r"(sf[3]), "r"(sf[4]), "r"(sf[5]), "r"(sf[6]),
               "r"(sf[7]), "r"(sf[8]), "r"(sf[9]), "r"(sf[10]), "r"(sf[11]), "r"(sf[12]),
               "r"(sf[13]), "r"(sf[14]), "r"(sf[15]), "r"(0u)
               : "memory");
}
// One tcgen05.alloc of all 512 columns by the calling warp (its call site names the warp and the
// phase), the base address to *tmem_slot (smem), the allocation permit relinquished.
// fence::before_thread_sync here, the barrier that follows and fence::after_thread_sync in the
// readers order their volatile read of the slot after the allocation; the kernel frees the columns
// (tcgen05.dealloc) before it exits.
__device__ __forceinline__ void gu_tc_alloc(uint32_t *tmem_slot) {
  __syncwarp();
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                   smem_u32(tmem_slot)),
               "r"(kTcCols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tc_fence_before();
}
// A slot's SFA bank: the 20 words of this warp's lane quarter at columns bank .. bank + 19 (the
// column map is stated at the callers), retired by wait::st.
__device__ __forceinline__ void tc_st_sfa20(uint32_t bank, const uint32_t (&v)[20]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(bank),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15])
               : "memory");
  asm volatile("tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};" ::"r"(bank + 16u),
               "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19])
               : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void qmx_group32_bf16_pair(const uint4 (&v)[2], uint8_t *payload,
                                                      uint16_t *scale_bf16, int lane,
                                                      uint32_t shfl_mask) {
  float f[16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t xw[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[8 * i + 2 * q] = bf16_lo(xw[q]);
      f[8 * i + 2 * q + 1] = bf16_hi(xw[q]);
      amax = fmaxf(amax, fmaxf(fabsf(f[8 * i + 2 * q]), fabsf(f[8 * i + 2 * q + 1])));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * q], mul), __fmul_rn(f[4 * q + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * q + 2], mul), __fmul_rn(f[4 * q + 3], mul));
    words[q] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint4 *>(payload + (lane & 1) * 16) =
      make_uint4(words[0], words[1], words[2], words[3]);
  if ((lane & 1) == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

__device__ __forceinline__ void qmx32_group32_f32_quad(const float4 (&v)[2], uint8_t *payload,
                                                       uint16_t *scale_bf16, int lane,
                                                       uint32_t shfl_mask) {
  const float f[8] = {v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w};
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    amax = fmaxf(amax, fabsf(f[i]));
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(shfl_mask, amax, 1));
  const int e = mx_exponent_f32_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t mask = qmx_payload_mask(e);
  uint32_t words[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t p01 = e4m3x2_from_f32(__fmul_rn(f[4 * i], mul), __fmul_rn(f[4 * i + 1], mul));
    const uint32_t p23 =
        e4m3x2_from_f32(__fmul_rn(f[4 * i + 2], mul), __fmul_rn(f[4 * i + 3], mul));
    words[i] = (p01 | (p23 << 16)) & mask;
  }
  *reinterpret_cast<uint2 *>(payload + (lane & 3) * 8) = make_uint2(words[0], words[1]);
  if ((lane & 3) == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

static_assert(kDownPageGroups == 10 && routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(1, 0, 0) == 160,
              "Down panel reader offsets match the packer");

// ---- NVFP4 routed Down: page pairs and ring items -----------------------------------------------
constexpr int kDown4Pairs = kRoutedDownPages / 2; // 14 page pairs = accumulators
constexpr int kDown4Items = kDown4Pairs * kDownKPages; // 28 ring items

// ---- OWNER / TAIL all-gather packets ------------------------------------------------------------
// All-gather packet generation. A page's eight data records carry one generation bit (bit 31 of
// their last word) and the page header carries the same bit (word 1, bit 0) next to the epoch: the
// writer flips the bit against the header its own copy of the page carried before (the bank's
// previous use for this token), so the data records of the previous use never pass as the new ones,
// whatever token counts the slot served in between (a token the call does not carry keeps its old
// records and generation). A reader takes the expected generation from a header that carries its
// epoch.
__device__ __forceinline__ uint32_t ag_header_generation(uint64_t header_lo) {
  return uint32_t(header_lo >> 32) & 1u;
}
// The header of this rank's own copy of a page, loaded ahead of the publish (its generation,
// flipped, is the page's next one; the load's latency overlaps the owner's polling when the words
// are first read at the publish).
__device__ __forceinline__ void ag_own_header_load(const uint8_t *own_header, uint64_t &lo,
                                                   uint64_t &hi) {
  ld_rec(own_header, lo, hi);
}
// Lanes rec 0..7 store the page's data records, lane rec 8 the page header (sign bits, the
// generation, the epoch): one sys-scope store instruction per warp for a peer pair's 9 records.
// signs: bit i = bit 31 of hidden_page[4 i + 3] (formed at the merge).
__device__ __forceinline__ void ag_page_publish(uint8_t *packet, int rec,
                                                const uint32_t *hidden_page, uint32_t signs,
                                                uint32_t epoch, uint32_t generation) {
  const bool hdr = rec == kMoeAgRecPerPage;
  const int r = hdr ? 0 : rec;
  const uint32_t w0 = hidden_page[4 * r], w1 = hidden_page[4 * r + 1], w2 = hidden_page[4 * r + 2],
                 w3 = hidden_page[4 * r + 3];
  st_rec(packet + size_t(rec) * kRecBytes, hdr ? signs : w0, hdr ? generation : w1, hdr ? 0u : w2,
         hdr ? epoch : ((w3 & 0x7fffffffu) | (generation << 31)));
}

} // namespace moe
} // namespace m3moe
