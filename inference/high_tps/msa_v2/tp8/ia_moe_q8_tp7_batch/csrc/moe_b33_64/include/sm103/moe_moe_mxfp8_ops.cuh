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
// The expert-major kernel's ROUTER phase stages the BF16 n rows in B buffers from kBigOff (idle
// scratch below the ring in that phase): kRouterStageBytes (three token tiles of kTokTile x
// (kRouterK x 2 + 16) B) holds them, the two 72-token tail buffers included (static_asserts at the
// router's buffer constants in moe_expert_major.cuh); the ring starts past them.
constexpr uint32_t kRouterStageBytes =
    3u * uint32_t(moeb::kTokTile) * (uint32_t(kRouterK) * 2u + 16u);
constexpr uint32_t kRingOff =
    kScratchBytes > kRouterStageBytes ? kScratchBytes : ((kRouterStageBytes + 127u) & ~127u);
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");
static_assert((kXsRawOff & 15) == 0 && (kQCap * kG) % 16 == 0 && (kActStride & 15) == 0,
              "bulk-copy destinations are 16-B aligned");

constexpr int kRouterActStride = kRouterK * 2 + 16;
constexpr uint32_t kRouterActBytes = uint32_t(kQCap) * kRouterActStride;
constexpr uint32_t kRouteKeyOff = uint32_t(kQCap) * kExperts * 4;
constexpr int kWarpRouteCandidates = kConsumerWarps * kTopExperts;
constexpr uint32_t kWarpRouteIdOff = kRouteKeyOff + kWarpRouteCandidates * 4;
static_assert(kWarpRouteCandidates == 32 &&
                  kWarpRouteIdOff + kWarpRouteCandidates * 4 <= kRouterActBytes,
              "one candidate per merge lane; local route scratch fits");

constexpr uint32_t kNormXOff = 0;
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4;
constexpr uint32_t kNormEnd = uint32_t(kH) * 6;
static_assert(kRouterActBytes <= kBigBytes &&
                  kRouteKeyOff + kWarpRouteCandidates * 4 == kWarpRouteIdOff,
              "router staging / route work fit");
static_assert(kNormEnd <= kBigBytes, "NORM rows fit the big region");
static_assert(kG == kGuPages * kConsumerWarps * 7 &&
                  kActScaleOff + kGuPages * kConsumerWarps * 16 <= kFoldOff,
              "seven-scale padded panels fit the reserved scale region");
constexpr uint32_t kDownActStride = kMoeActQRowStride;

static_assert(kTokSlots * kOwnerRows * 4 <= kBigBytes, "OWNER component planes fit");

constexpr int kRoutedDownPages = kDownPagesPerExpert / 4; // 64-row pages of one sibling group

__host__ __device__ constexpr int finalize_rec0(int part) { return part * kMoeAgPacketRecPerPage; }

__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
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
// Eight consecutive values (one half of a 16-block) -> four code bytes as one word: byte j = the
// two E2M1 codes (cvt.rn.satfinite.e2m1x2: RNE, saturation to +-6) of RN(v[2 j] mul) (low nibble)
// and RN(v[2 j + 1] mul), the products as RN pairs (mul2_rn), the four bytes packed by one mov.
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

__device__ __forceinline__ uint32_t nvfp4_codes8(const float *v, float mul) {
  float q[8];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    mul2_rn(q[2 * j], q[2 * j + 1], v[2 * j], v[2 * j + 1], mul, mul);
  uint32_t w;
  asm("{ .reg .b8 c0, c1, c2, c3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 c0, %2, %1;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 c1, %4, %3;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 c2, %6, %5;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 c3, %8, %7;\n\t"
      "mov.b32 %0, {c0, c1, c2, c3};\n\t}"
      : "=r"(w)
      : "f"(q[0]), "f"(q[1]), "f"(q[2]), "f"(q[3]), "f"(q[4]), "f"(q[5]), "f"(q[6]), "f"(q[7]));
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

__device__ __forceinline__ uint32_t mono_key(float v) {
  uint32_t b = __float_as_uint(v);
  if ((b << 1) == 0u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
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

// The gated activation of the GU epilogue: act = gate x sigmoid(1.702 gate) x (up + 1), gate / up
// rounded to BF16 and clamped first.
// Out of line (one copy for the unrolled shared-GU epilogue; same arithmetic).
__device__ __noinline__ float gu_activation(float gate, float up) {
  gate = round_bf16(gate);
  up = round_bf16(up);
  const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
  const float t_u = __fadd_rn(u, 1.0f);
  return __fmul_rn(__fmul_rn(g, sigmoid_f32(__fmul_rn(1.702f, g))), t_u);
}

// ---- NVFP4 routed GU (sparse layers) -----------------------------------------------------------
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
// 16 scale words of this warp's lane quarter at the even columns taddr, taddr + 2, .., taddr + 30;
// the odd columns are written zero. Every SFB address the MMAs take is an even column of this
// layout (the routed Down unit's kDnSfbCol + 2 k, its only caller).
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

static_assert(kDownPageGroups == 10 && routed_down_scale_offset(0, 5, 0) == 80 &&
                  routed_down_scale_offset(0, 4, 0) == 64 &&
                  routed_down_scale_offset(1, 0, 0) == 160,
              "Down panel reader offsets match the packer");

// ---- NVFP4 routed Down (sparse layers) ---------------------------------------------------------
constexpr int kDown4Pairs = kRoutedDownPages / 2; // 14 page pairs = accumulators
constexpr int kDown4Items = kDown4Pairs * kDownKPages; // 28 ring items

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
