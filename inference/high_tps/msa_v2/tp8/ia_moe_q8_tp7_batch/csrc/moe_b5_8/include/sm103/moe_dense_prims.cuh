#pragma once
// Primitives and the slot-protocol pieces of the dense-FFN layer kernel (moe_dense_body.cuh), in
// their own namespace so that the kernel depends on the shared ABI only (moe_m3_abi.h):
// memory-model helpers, mbarriers and bulk copies, BF16 / E4M3 / UE8M0 conversions, the tcgen05
// operations, the NORM record decode and the norm factor records, the OWNER fixed-tree sum with the
// all-gather packets and the TAIL (the expert-major kernel's code, same arithmetic, same record
// formats).
#include "moe_m3_abi.h"
#include "segment.h"

namespace m3moe {
namespace dense {

using moeb::Args;

// ---- memory model, barriers, copies -------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_gpu(uint32_t *a, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
// Waits until the predecessor grid has completed (its memory visible), then the generic -> async
// proxy fence.
__device__ __forceinline__ void fused_pred_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
constexpr uint32_t kEpochUnpublished = 0u;
__device__ __forceinline__ void epoch_publish(uint32_t *w, uint32_t e) { atomicExch(w, e); }
__device__ __forceinline__ uint32_t epoch_get(const uint32_t *w) {
  uint32_t e;
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(w));
  do {
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(e) : "r"(a) : "memory");
  } while (e == kEpochUnpublished);
  return e;
}
// A self-validating 16-B record of the arena's record formats (data and tag in one 16-B access).
__device__ __forceinline__ void st_rec(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                       uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void ld_rec(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, "
               "[%0], %1;\n\t"
               "@P1 bra DONE_%=;\n\tbra WAIT_%=;\n\tDONE_%=:\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst_smem, const void *src, uint32_t bytes,
                                         uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
// Warp-wide producer helpers: the side effect by the elected lane (elect.sync, full mask: the same
// lane each time).
__device__ __forceinline__ void p_arrive(uint32_t bar) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; @e mbarrier.arrive.shared::cta.b64 _, [%0]; }" ::
          "r"(bar)
      : "memory");
}
__device__ __forceinline__ void p_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1; }" ::"r"(bar),
               "r"(bytes)
               : "memory");
}
// One bulk copy by the calling lane itself (no election): the lanes of a warp issue their copies
// concurrently.
__device__ __forceinline__ void l_bulk_g2s(uint32_t dst_smem, const void *src, uint32_t bytes,
                                           uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void l_prefetch_l2(const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds_64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds_128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ uint32_t warp_uni(uint32_t v) {
  return __reduce_min_sync(0xffffffffu, v);
}

// ---- conversions --------------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float pow2i(int e) {
  return e >= -126 ? __uint_as_float(uint32_t(e + 127) << 23)
                   : __uint_as_float(0x00400000u >> (-126 - e));
}
// UE8M0 exponent of a 32-element group (the smallest e with 448 2^e >= amax; -127 for amax below
// the range).
__device__ __forceinline__ int mx_exponent_bf16_value(float amax) {
  const uint32_t b = __float_as_uint(amax) >> 16;
  const int be = int((b >> 7) & 0xffu);
  if (be == 0)
    return -127;
  int e = (be - 127) - 8 + int((b & 0x7fu) > 0x60u);
  return e < -127 ? -127 : (e > 127 ? 127 : e);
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
__device__ __forceinline__ float mx_scale_mul(int e) { return pow2i(-e); }
__device__ __forceinline__ uint32_t mx_scale_byte(int e) { return uint32_t(e + 127); }
__device__ __forceinline__ uint32_t qmx_payload_mask(int e) { return e == -127 ? 0u : 0xffffffffu; }
__device__ __forceinline__ float gemma_rs_mean(float mean, float eps) {
  return rsqrtf(__fadd_rn(mean, eps));
}
// The gated activation (gate / up rounded to BF16, clamps, FP32 SwiGLU-OAI with the exact sigmoid
// 1 / (1 + exp(-1.702 g)) in RN steps), inlined: the epilogues evaluate it for independent tokens.
__device__ __forceinline__ float gu_activation_i(float gate, float up) {
  gate = round_bf16(gate);
  up = round_bf16(up);
  const float g = fminf(gate, 7.0f), u = fminf(fmaxf(up, -7.0f), 7.0f);
  const float t_u = __fadd_rn(u, 1.0f);
  const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(1.702f, g))));
  return __fmul_rn(__fmul_rn(g, sg), t_u);
}
// z = x + r of BF16 words (pairs as f32x2) and their squares into s0 / s1 ((s + lo^2) + hi^2 in
// order).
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
// The norm factor records of token t (4 replicas, {rs, epoch} 8 B each, the arena's format).
__device__ __forceinline__ void publish_norm_factor(uint8_t *arena, int t, float rs,
                                                    uint32_t epoch) {
  const uint64_t bits = uint64_t(__float_as_uint(rs)) | (uint64_t(epoch) << 32);
#pragma unroll
  for (int r = 0; r < m3moe::arena::kNormRsReps; ++r) {
    auto *dst = reinterpret_cast<uint64_t *>(arena + m3moe::arena::norm_rs_off(t, r));
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(dst), "l"(bits) : "memory");
  }
}
// An h record of the arena's format ({x, y, z, epoch}, one 16-B store).
__device__ __forceinline__ void routed_act_store(void *dst, float x, float y, float z,
                                                 uint32_t epoch) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile(
      "{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.gpu.global.b128 [%0], r; }" ::"l"(dst),
      "l"(lo), "l"(hi)
      : "memory");
}

// ---- tcgen05 ------------------------------------------------------------------------------------
// No-swizzle K-major smem matrix descriptor: start, LBO (adjacent core matrices along K), SBO
// (adjacent 8-row groups) in 16-B units; bit 46 = version 1.
__device__ __forceinline__ uint64_t tc_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t((lbo & 0x3FFFFu) >> 4) << 16) |
         (uint64_t((sbo & 0x3FFFFu) >> 4) << 32) | (uint64_t(1) << 46);
}
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_alloc512(uint32_t *tmem_slot) {
  __syncwarp();
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                   smem_u32(tmem_slot)),
               "r"(512)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  tc_fence_before();
}
__device__ __forceinline__ void tc_ld32(uint32_t taddr, float (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
                 "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
                 "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
                 "=f"(v[31])
               : "r"(taddr)
               : "memory");
}
__device__ __forceinline__ void tc_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tc_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
// Two K32 steps of a 16-row tile into TMEM (16x128b x4: the lane's two m16n8k32 A fragments; the
// fragment order is the register layout of the shape: r0 / r1 lanes l / 4, l / 4 + 8 at column l %
// 4, r2 / r3 at column 4 + l % 4).
__device__ __forceinline__ void tc_st_mx2(uint32_t taddr, const uint4 &f0, const uint4 &f1) {
  asm volatile(
      "tcgen05.st.sync.aligned.16x128b.x4.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(f0.x), "r"(f0.y), "r"(f0.z), "r"(f0.w), "r"(f1.x), "r"(f1.y), "r"(f1.z), "r"(f1.w)
      : "memory");
}
__device__ __forceinline__ void tc_st_mx1(uint32_t taddr, const uint4 &f) {
  asm volatile("tcgen05.st.sync.aligned.16x128b.x2.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr), "r"(f.x),
               "r"(f.y), "r"(f.z), "r"(f.w)
               : "memory");
}
__device__ __forceinline__ void tc_cp_32x128b_e(uint32_t taddr, uint64_t desc) {
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; "
               "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1; }" ::"r"(taddr),
               "l"(desc)
               : "memory");
}
__device__ __forceinline__ void tc_mma_mxf8_e(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                              uint32_t sfa, uint32_t sfb, uint32_t accumulate) {
  asm volatile("{ .reg .pred acc, e; setp.ne.b32 acc, %6, 0; elect.sync _|e, 0xffffffff; "
               "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], "
               "[%5], acc; }" ::"r"(d),
               "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
__device__ __forceinline__ void tc_mma_mxf8_ta_e(uint32_t d, uint32_t a_tmem, uint64_t b,
                                                 uint32_t idesc, uint32_t sfa, uint32_t sfb,
                                                 uint32_t accumulate) {
  asm volatile("{ .reg .pred acc, e; setp.ne.b32 acc, %6, 0; elect.sync _|e, 0xffffffff; "
               "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], [%1], %2, %3, [%4], "
               "[%5], acc; }" ::"r"(d),
               "r"(a_tmem), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
__device__ __forceinline__ void tc_commit_e(uint32_t bar) {
  asm volatile(
      "{ .reg .pred e; elect.sync _|e, 0xffffffff; "
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0]; }" ::"r"(bar)
      : "memory");
}
// Instruction descriptor, kind::mxf8f6f4 block-scaled: A, B = E4M3, K-major, N = npad (bits 17..22:
// N / 8), UE8M0 scales (bit 23), M = 128 (bits 27..28: M / 128), SFB id bits 4..5, SFA id
// bits 29..30.
__device__ __forceinline__ uint32_t idesc_mxf8(int npad, uint32_t sf_id) {
  return (sf_id << 4) | (uint32_t(npad >> 3) << 17) | (1u << 23) | (1u << 27) | (sf_id << 29);
}

// ---- shared state, counters ---------------------------------------------------------------------
struct TaskSlot {
  uint32_t word;
  uint32_t aux;
};
constexpr uint32_t kTaskEnd = 0xffffffffu;
constexpr uint32_t kNoTicket = 0xffffffffu;
__shared__ size_t gd_counters; // arena offset of the call's counter set (counter_set_off(B))
__shared__ Args gd_args;
__shared__ uint32_t gd_epoch;
__shared__ uint32_t gd_epoch_b;
__shared__ __align__(8) uint64_t gd_nin_bar[3]; // NORM: (unused), residual row, gamma
__shared__ __align__(8) uint64_t gd_tfull_bar[2];
__shared__ __align__(8) uint64_t gd_tfree_bar[2];
__shared__
    __align__(8) uint64_t gd_norm_bar; // this CTA's consumers left NORM (the stage pool is free)
constexpr int kDsBufMax = 6;           // stage buffers at most (barrier slots)
constexpr uint32_t kDsBarStride = 8u * uint32_t(kDsBufMax);
__shared__ __align__(
    8) uint64_t gd_bar[3 * kDsBufMax]; // stage buffers: full[], cfree[] (8 warps), mdone[] (commit)
__shared__
    __align__(8) uint64_t gd_ready[4]; // TMEM / sfa staging buffer ta prepared (8 consumer warps)
__shared__ __align__(
    8) uint64_t gd_mdt[4]; // TMEM / sfa staging buffer ta free again (commit of its stage)
// Stage descriptors for the MMA-issuing warp, one per stage buffer: kind (kStageGu / kStageDn /
// kStageEnd), the MMA N, whether the stage's first MMA accumulates. Written by the producer before
// its arrival on full[b].
struct StageInfo {
  uint32_t kind, w, acc0, pad;
};
constexpr uint32_t kStageGu = 1u, kStageDn = 2u, kStageEnd = 3u;
__shared__ StageInfo
    gd_stage[kDsBufMax]; // per stage buffer: the producer's descriptor of its current stage
__shared__ TaskSlot gd_task[2];
__shared__ uint32_t gd_tmem;
__shared__ uint32_t gd_word;

__device__ __forceinline__ uint32_t *dz_cnt(uint8_t *arena, int id) {
  return reinterpret_cast<uint32_t *>(arena + gd_counters +
                                      size_t(id) * m3moe::arena::kCounterLine);
}
__device__ __forceinline__ uint32_t dz_claim(uint8_t *arena, int id) {
  return atomicAdd(dz_cnt(arena, id), 1u);
}
__device__ __forceinline__ uint32_t dz_p_claim(uint8_t *arena, int id) {
  uint32_t v = 0u;
  if ((threadIdx.x & 31u) == 0u)
    v = dz_claim(arena, id);
  return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ void dz_stamp(const Args &a, int cta, int i) {
  if (a.trace != nullptr) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.trace[cta * 32 + i] = t;
  }
}
// Delay injection (MoeArgsMx::delay_ns: 0 in every launch of the product API; the validation tests
// set it on one rank to make its publishes late): hold the consumers back by ns nanoseconds.
__device__ __forceinline__ void delay_consumers(int ns, int tid) {
  if (ns <= 0)
    return;
  if (tid == 0) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(200);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < uint64_t(uint32_t(ns)));
  }
  consumer_sync();
}
__device__ __forceinline__ void dz_load_args(Args &a, const MoeArgsMx &m, int tokens,
                                             int requests) {
  a.rank = m.rank;
  a.tokens = tokens;
  a.requests = requests;
  a.nvfp4 = m.nvfp4;
#pragma unroll
  for (int r = 0; r < kWorld; ++r)
    a.peers[r] = m.peers[r];
  a.ia_arena = m.ia_arena;
  a.attn_out = m.attn_out;
  a.residual_in = m.residual_in;
  a.norm_weight = m.norm_weight;
  a.bias = m.bias;
  a.router_pages = m.router_pages;
  a.gu_pages = m.gu_pages;
  a.down_pages = m.down_pages;
  a.sh_gu_pages = m.sh_gu_pages;
  a.sh_down_pages = m.sh_down_pages;
  a.g1 = m.g1;
  a.alpha2 = m.alpha2;
  a.down_input_global = m.down_input_global;
  a.hidden_states = m.hidden_states;
  a.residual_out = m.residual_out;
  a.output = m.output;
  a.aux_out = m.aux_out;
  a.route_ids = m.route_ids;
  a.trace = m.trace;
  a.delay_ns = m.delay_ns;
  a.reserved = m.reserved;
}

// ---- NORM: the attention row from the IA arena's all-gather records -----------------------------
// The owners' records in the instance's owner geometry (ia::AttnOwners: the attention ranks 1..7,
// 1024 rows each; rank0 owns none).
using NormOwners = ia::AttnOwners<ia::attn_owner_count(m3batch::seg::kThisSegment)>;
constexpr uint32_t kNormXOff = 0;                    // x row (BF16)
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;   // residual row
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4; // gamma
constexpr uint32_t kNormRedOff = uint32_t(kH) * 6;   // reduction words [40] f32
constexpr uint32_t kNormEnd = kNormRedOff + 256u;
constexpr int kNormRecs = NormOwners::kAgRecPerTok;
constexpr int kNormTotal = NormOwners::kCount * kNormRecs;
constexpr int kNormRecPer = (kNormTotal + kConsumerThreads - 1) / kConsumerThreads;
__device__ __forceinline__ void put_rec(uint32_t *dst, int rec, uint64_t lo, uint64_t hi) {
  dst[0] = uint32_t(lo);
  if (rec % ia::kAgRecPerGroup != ia::kAgRecPerGroup - 1) {
    dst[1] = uint32_t(lo >> 32);
    dst[2] = uint32_t(hi);
  }
}
__device__ __forceinline__ const uint8_t *dz_norm_rec_addr(const Args &a, uint32_t epoch, int t,
                                                           int i) {
  const int k = i / kNormRecs, r = i - k * kNormRecs;
  return a.ia_arena + NormOwners::inbox2_off(epoch, NormOwners::kFirst + k, t, r);
}
__device__ __forceinline__ void dz_norm_row_issue(const Args &a, uint32_t epoch, int t, int tid,
                                                  uint64_t (&lo)[kNormRecPer],
                                                  uint64_t (&hi)[kNormRecPer]) {
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kNormTotal)
      ld_rec(dz_norm_rec_addr(a, epoch, t, i), lo[j], hi[j]);
  }
}
// Re-polls the records whose tag is not this call's epoch, then the x row into smem (and, on the
// call's last layer, the other owners' slices into attn_out).
__device__ __forceinline__ void dz_norm_row_finish(const Args &a, uint32_t epoch, int t,
                                                   uint8_t *smem, int tid, bool out_slices,
                                                   uint64_t (&lo)[kNormRecPer],
                                                   uint64_t (&hi)[kNormRecPer]) {
  constexpr int kGrp = ia::kAgRecPerGroup;
  constexpr int kTotal = kNormTotal;
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j)
    if (tid + j * kConsumerThreads < kTotal)
      pending |= 1u << j;
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < kNormRecPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
#pragma unroll
    for (int j = 0; j < kNormRecPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(dz_norm_rec_addr(a, epoch, t, tid + j * kConsumerThreads), lo[j], hi[j]);
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kTotal) {
      const int k = i / kNormRecs, r = i - k * kNormRecs, owner = NormOwners::kFirst + k;
      const int g = r / kGrp;
      const int elem = NormOwners::row0(owner) + g * 32 + (r - g * kGrp) * 6;
      put_rec(reinterpret_cast<uint32_t *>(smem + kNormXOff + elem * 2), r, lo[j], hi[j]);
      if (out_slices && owner != a.rank)
        put_rec(reinterpret_cast<uint32_t *>(a.attn_out + size_t(t) * kH + elem), r, lo[j], hi[j]);
    }
  }
}
// Token t's NORM publications (tid 0, behind the barrier that follows its stores): the proxy fence,
// one release fence, the token's stamp and kCntNormDone.
__device__ __forceinline__ void norm_publish(uint8_t *arena, uint32_t epoch, int t) {
  fence_proxy_async_global();
  fence_acq_rel_gpu();
  st_relaxed_gpu(reinterpret_cast<uint32_t *>(arena + m3moe::arena::kStamps) + norm_token_stamp(t),
                 epoch);
  red_relaxed_gpu_add(dz_cnt(arena, moeb::kCntNormDone), 1u);
}

// ---- OWNER: token t, pages pg0 .. pg1 - 1 of this rank's owner slice ----------------------------
__device__ __forceinline__ uint32_t ag_header_generation(uint64_t header_lo) {
  return uint32_t(header_lo >> 32) & 1u;
}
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
__host__ __device__ constexpr int finalize_rec0(int part) { return part * kMoeAgPacketRecPerPage; }
// The eight sources' RS records of up to two records per thread, polled together on their tags,
// summed in the fixed 8 -> 4 -> 2 -> 1 tree (f32x2 for words 0 / 1, scalar word 2), one BF16
// rounding.
__device__ __forceinline__ void owner_poll_sum_x2(const uint8_t *base0, const uint8_t *base1,
                                                  int nrec, size_t stride, uint32_t epoch,
                                                  float (&v)[2][3]) {
  uint64_t lo[2][kWorld], hi[2][kWorld];
#pragma unroll
  for (int q = 0; q < 2; ++q)
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (q < nrec)
        ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
      else
        hi[q][src] = uint64_t(epoch) << 32, lo[q][src] = 0u;
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        ok &= (uint32_t(hi[q][src] >> 32) == epoch);
    if (ok)
      break;
#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int src = 0; src < kWorld; ++src)
        if (uint32_t(hi[q][src] >> 32) != epoch)
          ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
  }
  const auto add2 = [](uint64_t x, uint64_t y) {
    uint64_t d;
    asm("{ .reg .b64 a, b;\n mov.b64 a, %1;\n mov.b64 b, %2;\n add.rn.f32x2 a, a, b;\n mov.b64 %0, "
        "a; }"
        : "=l"(d)
        : "l"(x), "l"(y));
    return d;
  };
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    uint64_t t01[kWorld / 2];
    float t2[kWorld / 2];
#pragma unroll
    for (int src = 0; src < kWorld / 2; ++src) {
      t01[src] = add2(lo[q][src], lo[q][src + kWorld / 2]);
      t2[src] = __fadd_rn(__uint_as_float(uint32_t(hi[q][src])),
                          __uint_as_float(uint32_t(hi[q][src + kWorld / 2])));
    }
#pragma unroll
    for (int w = kWorld >> 2; w > 0; w >>= 1)
#pragma unroll
      for (int i = 0; i < w; ++i) {
        t01[i] = add2(t01[i], t01[i + w]);
        t2[i] = __fadd_rn(t2[i], t2[i + w]);
      }
    v[q][0] = round_bf16(__uint_as_float(uint32_t(t01[0])));
    v[q][1] = round_bf16(__uint_as_float(uint32_t(t01[0] >> 32)));
    v[q][2] = round_bf16(t2[0]);
  }
}
// OWNER part bounds: the dense layers' OWNER runs P = tail_parts(N, kDownPagesPerSlice / 2) =
// min(max(kGrid / N, 1), 7) >= 2 parts per token for every N of the segment (kGrid / kNMax >= 2),
// so a part spans at most kOwnPagesMax = ceil(14 / 2) = 7 pages (448 rows): two residual rows and
// two all-gather packet records per consumer thread, and the part's records rec0 .. rec1 (at most
// (448 + 4) / 3 = 150) one per consumer thread.
constexpr int kDzOwnPartsMin = 2;
static_assert(kGrid / m3batch::seg::ThisRange::kNMax >= kDzOwnPartsMin &&
                  kDownPagesPerSlice / 2 >= kDzOwnPartsMin,
              "every dense OWNER partition of the segment has at least two parts per token");
constexpr int kOwnPagesMax = (kDownPagesPerSlice + kDzOwnPartsMin - 1) / kDzOwnPartsMin;   // 7
constexpr int kOwnRowsMax = kOwnPagesMax * kDownRowsPerPage;                               // 448
constexpr int kOwnRowsPerThread = (kOwnRowsMax + kConsumerThreads - 1) / kConsumerThreads; // 2
constexpr int kOwnPubPerThread =
    (kWorld * kOwnPagesMax * kMoeAgPacketRecPerPage + kConsumerThreads - 1) / kConsumerThreads; // 2
static_assert((kOwnRowsMax + 4) / 3 <= kConsumerThreads,
              "one OWNER record per consumer thread, also for a part starting inside a record");
// The eight ranks' records of the pages' rows summed (BF16), the pages' all-gather packets into
// every rank's inbox2 slot of this rank (own slot too), then the own slice's hidden / output / aux
// rows. own_s: smem staging of the slice's rows (896 x 2 B) and sign words.
__device__ __forceinline__ void dz_owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             int pg0, int pg1, uint8_t *own_s, int tid) {
  const int row0 = pg0 * kDownRowsPerPage, row1 = pg1 * kDownRowsPerPage, nrows = row1 - row0;
  const int rec0 = row0 / 3, rec1 = (row1 - 1) / 3;
  uint16_t *hidden = reinterpret_cast<uint16_t *>(own_s);
  uint32_t *signs = reinterpret_cast<uint32_t *>(own_s + kOwnerRows * 2);
  constexpr size_t kSrcStride =
      moeb::arena::inbox1_off(0u, 1, 0, 0) - moeb::arena::inbox1_off(0u, 0, 0, 0);
  const int per_peer = (pg1 - pg0) * kMoeAgPacketRecPerPage;
  uint64_t own_lo[kOwnPubPerThread], own_hi[kOwnPubPerThread];
#pragma unroll
  for (int k = 0; k < kOwnPubPerThread; ++k) {
    const int idx = tid + k * kConsumerThreads;
    own_lo[k] = own_hi[k] = 0u;
    if (idx < kWorld * per_peer) {
      const int pl = (idx % per_peer) / kMoeAgPacketRecPerPage;
      ld_rec(a.peers[a.rank] + moeb::arena::moe_inbox2_off(
                                   epoch, a.rank, t, finalize_rec0(pg0 + pl) + kMoeAgRecPerPage),
             own_lo[k], own_hi[k]);
    }
  }
  uint16_t rw16[kOwnRowsPerThread];
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows + row0;
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    rw16[k] =
        i < nrows ? __ldcg(reinterpret_cast<const unsigned short *>(a.residual_out) + off0 + i) : 0;
  }
  // Record rec0 + tid (rec1 - rec0 < kConsumerThreads: static_assert at kOwnRowsMax), polled
  // and summed by owner_poll_sum_x2 with one record (nrec = 1: the second record's words are preset
  // to the epoch and never loaded, and its sums are not used).
  {
    const int ra = rec0 + tid;
    if (ra <= rec1) {
      float v[2][3];
      const uint8_t *const base = arena + moeb::arena::inbox1_off(epoch, 0, t, ra);
      owner_poll_sum_x2(base, base, 1, kSrcStride, epoch, v);
      const int r = 3 * ra;
#pragma unroll
      for (int c = 0; c < 3; ++c)
        if (r + c >= row0 && r + c < row1)
          hidden[r + c - row0] = f32_to_bf16_bits(v[0][c]);
    }
  }
  consumer_sync();
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    if (i < nrows) {
      const uint32_t m = __ballot_sync(0xffffffffu, (uint32_t(hidden[i]) >> 15) & 1u);
      if ((i & 31) == 0)
        signs[i >> 5] = ((m >> 7) & 1u) | ((m >> 14) & 2u) | ((m >> 21) & 4u) | ((m >> 28) & 8u);
    }
  }
  consumer_sync();
#pragma unroll
  for (int k = 0; k < kOwnPubPerThread; ++k) {
    const int idx = tid + k * kConsumerThreads;
    if (idx < kWorld * per_peer) {
      const int remote = idx / per_peer, r = idx - remote * per_peer;
      const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch,
                      ag_header_generation(own_lo[k]) ^ 1u);
    }
  }
#pragma unroll
  for (int k = 0; k < kOwnRowsPerThread; ++k) {
    const int i = tid + k * kConsumerThreads;
    if (i < nrows) {
      const uint16_t hbits = hidden[i];
      const size_t off = off0 + i;
      reinterpret_cast<uint16_t *>(a.hidden_states)[off] = hbits;
      const uint16_t obits = f32_to_bf16_bits(__fadd_rn(__uint_as_float(uint32_t(hbits) << 16),
                                                        __uint_as_float(uint32_t(rw16[k]) << 16)));
      reinterpret_cast<uint16_t *>(a.output)[off] = obits;
      if (a.aux_out != nullptr)
        reinterpret_cast<uint16_t *>(a.aux_out)[off] = obits;
    }
  }
  consumer_sync();
}

// ---- TAIL: token t, data records i0 .. i1 - 1 of the seven other owners' slices -----------------
constexpr int kTailRecsPerOwner = kDownPagesPerSlice * kMoeAgRecPerPage; // 112
constexpr int kTailRecs = (kWorld - 1) * kTailRecsPerOwner;              // 784
constexpr int kTailBatch = (kTailRecs + kConsumerThreads - 1) / kConsumerThreads;
static_assert(kTailBatch == 4, "four TAIL records per thread");
__device__ __forceinline__ void dz_tail_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                            int i0, int i1, int tid) {
  const uint8_t *ro = reinterpret_cast<const uint8_t *>(a.residual_out) + size_t(t) * kH * 2;
  uint8_t *hs = reinterpret_cast<uint8_t *>(a.hidden_states) + size_t(t) * kH * 2;
  uint8_t *out = reinterpret_cast<uint8_t *>(a.output) + size_t(t) * kH * 2;
  const uint8_t *src[kTailBatch], *header[kTailBatch];
  size_t off[kTailBatch];
  int rec_in[kTailBatch];
  uint64_t lo[kTailBatch], hi[kTailBatch], hlo[kTailBatch], hhi[kTailBatch];
  uint4 residual[kTailBatch];
#pragma unroll
  for (int b = 0; b < kTailBatch; ++b) {
    const int idx = min(i0 + tid + b * kConsumerThreads, i1 - 1);
    const int peer_group = idx / kTailRecsPerOwner, rr = idx - peer_group * kTailRecsPerOwner;
    const int o = (a.rank - 1 - peer_group) & (kWorld - 1);
    const int part = rr / kMoeAgRecPerPage;
    rec_in[b] = rr - part * kMoeAgRecPerPage;
    const int rec0 = finalize_rec0(part);
    const int c0 = part * kDownRowsPerPage + 8 * rec_in[b];
    off[b] = size_t(o) * (kOwnerRows * 2) + size_t(c0) * 2;
    src[b] = arena + moeb::arena::moe_inbox2_off(epoch, o, t, rec0 + rec_in[b]);
    header[b] = arena + moeb::arena::moe_inbox2_off(epoch, o, t, rec0 + kMoeAgRecPerPage);
    residual[b] = *reinterpret_cast<const uint4 *>(ro + off[b]);
    ld_rec(src[b], lo[b], hi[b]);
    ld_rec(header[b], hlo[b], hhi[b]);
  }
  for (;;) {
    bool miss = false;
#pragma unroll
    for (int b = 0; b < kTailBatch; ++b) {
      if (uint32_t(hhi[b] >> 32) != epoch) {
        ld_rec(header[b], hlo[b], hhi[b]);
        miss = true;
      } else if (uint32_t(hi[b] >> 63) != ag_header_generation(hlo[b])) {
        ld_rec(src[b], lo[b], hi[b]);
        miss = true;
      }
    }
    if (!miss)
      break;
  }
#pragma unroll
  for (int b = 0; b < kTailBatch; ++b) {
    if (i0 + tid + b * kConsumerThreads < i1) {
      const uint32_t rw[4] = {residual[b].x, residual[b].y, residual[b].z, residual[b].w};
      const uint32_t last =
          (uint32_t(hi[b] >> 32) & 0x7fffffffu) | (((uint32_t(hlo[b]) >> rec_in[b]) & 1u) << 31);
      const uint32_t w[4] = {uint32_t(lo[b]), uint32_t(lo[b] >> 32), uint32_t(hi[b]), last};
      uint32_t ow[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        ow[q] = pack_bf16x2(__fadd_rn(bf16_lo(w[q]), bf16_lo(rw[q])),
                            __fadd_rn(bf16_hi(w[q]), bf16_hi(rw[q])));
      *reinterpret_cast<uint4 *>(hs + off[b]) = make_uint4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<uint4 *>(out + off[b]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      if (a.aux_out != nullptr)
        *reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(a.aux_out) + size_t(t) * kH * 2 +
                                   off[b]) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
  }
}
// Parts per token of the FIN / OWNER / TAIL tasks: floor(kGrid / N) (at least 1), at most pmax.
__device__ __forceinline__ int tail_parts(int n, int pmax) {
  const int p = kGrid / n > 1 ? kGrid / n : 1;
  return p < pmax ? p : pmax;
}

} // namespace dense
} // namespace m3moe
