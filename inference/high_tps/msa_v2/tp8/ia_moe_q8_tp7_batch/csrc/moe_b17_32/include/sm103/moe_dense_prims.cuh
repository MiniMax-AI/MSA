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
// The acquire that ends a relaxed poll: one ld.acquire.gpu of the polled word once the poll saw its
// target (it reads that value or a later one of the word's modification order, so it synchronizes
// with every release whose value the poll observed; the word is not reset before the call's end),
// ordering the thread's later accesses like the fence.
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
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
__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
// Read-only global loads of the packed weight pages (constant for the kernel's lifetime; no L1
// allocation) with an L2 evict-first policy for data read once per call (the streamed weight pages,
// NORM's residual rows): an access-policy hint only (no retention control); the pages do not
// displace the call's scratch (XQ rows, h image, partials) from L2.
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 ldg_nc_128_ef(const void *p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint2 ldg_nc_64_ef(const void *p, uint64_t pol) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t ldg_nc_32_ef(const void *p, uint64_t pol) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
               : "=r"(v)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t ldg_nc_u16_ef(const void *p, uint64_t pol) {
  uint16_t v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
               : "=h"(v)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void bulk_g2s_ef(uint32_t dst_smem, const void *src, uint32_t bytes,
                                            uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], "
               "%4;" ::"r"(dst_smem),
               "l"(src), "r"(bytes), "r"(bar), "l"(pol)
               : "memory");
}
// L2 prefetch of a weight-page range (bytes a multiple of 16, a 16-B aligned) with the same
// evict-first policy as the loads that later consume it: a hint only (no data reaches the SM).
__device__ __forceinline__ void prefetch_l2_ef(const void *src, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src),
               "r"(bytes), "l"(pol)
               : "memory");
}
// Drops the 128-B L2 line at a (128-B aligned) without writing it back: only after the line's last
// reader in the call consumed its loads; the scratch is rewritten in a later call before it is read
// again.
__device__ __forceinline__ void discard_l2_line(const void *a) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(a) : "memory");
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
__device__ __forceinline__ float bf16_lo(uint32_t packed) { return __uint_as_float(packed << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t packed) {
  return __uint_as_float(packed & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); // pure: free to schedule
  return r;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
  return uint16_t(pack_bf16x2(v, 0.f) & 0xffffu);
}
__device__ __forceinline__ float round_bf16(float v) { return bf16_lo(pack_bf16x2(v, 0.f)); }
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(r)
      : "f"(hi), "f"(lo)); // pure: free to schedule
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
// The gated activation of the GU epilogue: the whole-range root's gu_activation (gate / up rounded
// to BF16, clamps g = min(gate, 7), u = clamp(up, -7, 7), FP32 SwiGLU-OAI h = (g x sigmoid(1.702
// g)) x (u + 1) with the root's sigmoid 1 / (1 + exp(-1.702 g)) (__fdiv_rn, expf) and RN products).
// Element-wise f32x2 helpers (two IEEE RN operations per instruction: the same results as two
// scalar ones).
__device__ __forceinline__ void add_f32x2(float &d0, float &d1, float a0, float a1, float b0,
                                          float b1) {
  asm("{ .reg .b64 va, vb;\n mov.b64 va, {%2, %3};\n mov.b64 vb, {%4, %5};\n add.rn.f32x2 va, va, "
      "vb;\n"
      " mov.b64 {%0, %1}, va; }"
      : "=f"(d0), "=f"(d1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
__device__ __forceinline__ void mul_f32x2(float &d0, float &d1, float a0, float a1, float b0,
                                          float b1) {
  asm("{ .reg .b64 va, vb;\n mov.b64 va, {%2, %3};\n mov.b64 vb, {%4, %5};\n mul.rn.f32x2 va, va, "
      "vb;\n"
      " mov.b64 {%0, %1}, va; }"
      : "=f"(d0), "=f"(d1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
// Two gated activations (the expression above, of (gate0, up0) and (gate1, up1)) with the products
// and sums as f32x2 pairs and the BF16 roundings as one cvt.rn.bf16x2: per element the operations
// of the root's scalar expression in the same order, bit for bit for equal gate / up sums.
__device__ __forceinline__ void gu_activation_f2(float gate0, float gate1, float up0, float up1,
                                                 float &h0, float &h1) {
  const uint32_t gw = pack_bf16x2(gate0, gate1), uw = pack_bf16x2(up0, up1);
  const float g0 = fminf(bf16_lo(gw), 7.0f), g1 = fminf(bf16_hi(gw), 7.0f);
  const float u0 = fminf(fmaxf(bf16_lo(uw), -7.0f), 7.0f),
              u1 = fminf(fmaxf(bf16_hi(uw), -7.0f), 7.0f);
  float t0, t1, x0, x1, gs0, gs1;
  add_f32x2(t0, t1, u0, u1, 1.0f, 1.0f);
  mul_f32x2(x0, x1, 1.702f, 1.702f, g0, g1);
  const float s0 = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x0)));
  const float s1 = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x1)));
  mul_f32x2(gs0, gs1, g0, g1, s0, s1);
  mul_f32x2(h0, h1, gs0, gs1, t0, t1);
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
__device__ __forceinline__ void tc_ld16(uint32_t taddr, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(taddr)
               : "memory");
}
// 16 lanes x 256 bits (16x256b): lane l of the warp gets TMEM lanes base + l / 4 (r0, r1) and base
// + l / 4 + 8 (r2, r3) at columns 2 (l % 4), 2 (l % 4) + 1 of each eight-column chunk k (registers
// 4 k .. 4 k + 3).
__device__ __forceinline__ void tc_ld16x256_x2(uint32_t taddr, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(taddr)
               : "memory");
}
__device__ __forceinline__ void tc_ld16x256_x4(uint32_t taddr, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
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
// One 32-bit column of 16 TMEM lanes per half warp: threads 0..15 -> lanes taddr.lane + t, column
// taddr.col; threads 16..31 -> the same lanes, column taddr.col + 4.
__device__ __forceinline__ void tc_st_16x32bx2_h4(uint32_t taddr, uint32_t v) {
  asm volatile("tcgen05.st.sync.aligned.16x32bx2.x1.b32 [%0], 4, {%1};" ::"r"(taddr), "r"(v)
               : "memory");
}
__device__ __forceinline__ void tc_st_mx1(uint32_t taddr, const uint4 &f) {
  asm volatile("tcgen05.st.sync.aligned.16x128b.x2.b32 [%0], {%1,%2,%3,%4};" ::"r"(taddr), "r"(f.x),
               "r"(f.y), "r"(f.z), "r"(f.w)
               : "memory");
}
// Single-thread forms (the caller is the one elected lane of the issuing warp).
__device__ __forceinline__ void tc_cp_32x128b_1(uint32_t taddr, uint64_t desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(taddr), "l"(desc)
               : "memory");
}
__device__ __forceinline__ void tc_mma_mxf8_ta_1(uint32_t d, uint32_t a_tmem, uint64_t b,
                                                 uint32_t idesc, uint32_t sfa, uint32_t sfb,
                                                 uint32_t accumulate) {
  asm volatile("{ .reg .pred acc; setp.ne.b32 acc, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], [%1], %2, %3, [%4], "
               "[%5], acc; }" ::"r"(d),
               "r"(a_tmem), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate)
               : "memory");
}
__device__ __forceinline__ void tc_commit_1(uint32_t bar) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(bar)
      : "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0u;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(pred));
  return pred != 0u;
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
__shared__ __align__(8) uint64_t
    gd_fin_bar[4]; // FIN: the task's partial rows by two-owner chunk (bulk copies)
__shared__ __align__(8) uint64_t
    gd_gu_next; // GU: the current GU unit passed its split barrier (next claim)
__shared__ __align__(8) uint64_t
    gd_hs_free; // GU: the previous GU unit's h staging was read (further GU unit)
__shared__ __align__(8) uint64_t gd_tfull_bar[2];
__shared__ __align__(8) uint64_t gd_tfree_bar[2];
__shared__
    __align__(8) uint64_t gd_norm_bar; // this CTA's consumers left NORM (the stage pool is free)
__shared__ __align__(8) uint64_t gd_pf_bar; // NORM's first (N <= kGrid; or the CTA has no token) /
                                            // last (N > kGrid) residual-row copy is issued: the GU
                                            // weight prefetch may go
__shared__ __align__(8) uint64_t
    gd_exit_req; // consumer tid 0's kCntExit request to the issuing warp (once per CTA)
__shared__ __align__(8) uint64_t
    gd_exit_done; // the issuing warp's kCntExit arrival returned (gd_exit_old)
__shared__ uint32_t gd_exit_old;
constexpr int kDsBufMax = 6; // stage buffers at most (barrier slots)
constexpr uint32_t kDsBarStride = 8u * uint32_t(kDsBufMax);
__shared__ __align__(
    8) uint64_t gd_bar[3 * kDsBufMax]; // stage buffers: full[], cfree[] (8 warps), mdone[] (commit)
__shared__ __align__(
    8) uint64_t gd_ready[4]; // TMEM A / SFA buffer ta prepared (8 consumer warps + expect_tx)
__shared__ TaskSlot gd_task[2];
// Release warp (warp kConsumerWarps, moe_dense_body.cuh): a ring of request descriptors with their
// request / free mbarriers.
struct RelDesc {
  uint32_t kind, pad;
  uint64_t arg;
};
__shared__ RelDesc gd_rel_desc[8]; // two release warps x four ring slots
__shared__ __align__(8) uint64_t gd_rel_req[8];
__shared__ __align__(8) uint64_t gd_rel_free[8];
__shared__ uint32_t gd_tmem;
__shared__ uint32_t gd_word;
__shared__ uint32_t gd_own_next; // OWNER: tid 0's next ticket, broadcast at a task's first barrier
                                 // (pipelined loads)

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
// Every field but tokens / requests (int fields of their own, which tid 0 writes after its
// request-table read; both writes precede the CTA barrier that precedes every reader).
__device__ __forceinline__ void dz_load_args(Args &a, const MoeArgsMx &m) {
  a.rank = m.rank;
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
constexpr uint32_t kNormXOff = 0;                    // x row (BF16)
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;   // residual row
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4; // gamma
constexpr uint32_t kNormRedOff = uint32_t(kH) * 6;   // reduction words [40] f32
constexpr uint32_t kNormEnd = kNormRedOff + 256u;
constexpr int kNormRecs = ia::kAgRecPerTok;
constexpr int kNormRecPer = (kWorld * kNormRecs + kConsumerThreads - 1) / kConsumerThreads;
__device__ __forceinline__ void put_rec(uint32_t *dst, int rec, uint64_t lo, uint64_t hi) {
  dst[0] = uint32_t(lo);
  if (rec % ia::kAgRecPerGroup != ia::kAgRecPerGroup - 1) {
    dst[1] = uint32_t(lo >> 32);
    dst[2] = uint32_t(hi);
  }
}
__device__ __forceinline__ const uint8_t *dz_norm_rec_addr(const Args &a, uint32_t epoch, int t,
                                                           int i) {
  const int owner = i / kNormRecs, r = i - owner * kNormRecs;
  return a.ia_arena + ia::inbox2_off(epoch, owner, t, r);
}
__device__ __forceinline__ void dz_norm_row_issue(const Args &a, uint32_t epoch, int t, int tid,
                                                  uint64_t (&lo)[kNormRecPer],
                                                  uint64_t (&hi)[kNormRecPer]) {
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    if (i < kWorld * kNormRecs)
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
  constexpr int kTotal = kWorld * kNormRecs;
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
      const int owner = i / kNormRecs, r = i - owner * kNormRecs;
      const int g = r / kGrp;
      const int elem = owner * ia::kOwnerRows + g * 32 + (r - g * kGrp) * 6;
      put_rec(reinterpret_cast<uint32_t *>(smem + kNormXOff + elem * 2), r, lo[j], hi[j]);
      if (out_slices && owner != a.rank)
        put_rec(reinterpret_cast<uint32_t *>(a.attn_out + size_t(t) * kH + elem), r, lo[j], hi[j]);
    }
  }
}
// Token t's NORM publications (a release warp, behind the barrier that follows its stores): one
// release fence, the token's stamp and kCntNormDone. The generic -> async proxy edge of the row
// images (and of residual_out, which a later layer's NORM bulk-copies) is fenced on both sides:
// every consumer thread of ds_norm_token executes fence.proxy.async.global after its stores and
// before the barrier that precedes the post, and the GU producer's copying lane fences between its
// kCntNormDone acquire and its copies.
__device__ __forceinline__ void norm_publish(uint8_t *arena, uint32_t epoch, int t) {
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
__device__ __forceinline__ void owner_issue_x2(const uint8_t *base0, const uint8_t *base1, int nrec,
                                               size_t stride, uint32_t epoch,
                                               uint64_t (&lo)[2][kWorld],
                                               uint64_t (&hi)[2][kWorld]) {
#pragma unroll
  for (int q = 0; q < 2; ++q)
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (q < nrec)
        ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src]);
      else
        hi[q][src] = uint64_t(epoch) << 32, lo[q][src] = 0u;
}
// lo / hi: the records' first reads (owner_issue_x2, possibly issued during the previous OWNER
// task): records whose tag is not this call's epoch are re-read until it is.
__device__ __forceinline__ void owner_poll_sum_x2(const uint8_t *base0, const uint8_t *base1,
                                                  size_t stride, uint32_t epoch,
                                                  uint64_t (&lo)[2][kWorld],
                                                  uint64_t (&hi)[2][kWorld], float (&v)[2][3]) {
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
constexpr int kOwnRowsPerThread = (kOwnerRows + kConsumerThreads - 1) / kConsumerThreads; // 4
static_assert(moeb::kRsRecPerSlice <= 2 * kConsumerThreads, "two OWNER records per thread at most");
// The eight ranks' records of the pages' rows summed (BF16), the pages' all-gather packets into
// every rank's inbox2 slot of this rank (own slot too), then the own slice's hidden / output / aux
// rows. own_s: smem staging of the slice's rows (896 x 2 B) and sign words. tid 0 claims the CTA's
// next OWNER ticket (own_next) at the task's start and, on a middle layer when that claim found no
// further ticket, posts the CTA's exit request (exit_done); exit_old is not written (the arrival's
// value returns through gd_exit_old). One OWNER task's first reads (every thread; whole-slice
// tasks): the eight sources' RS records of the thread's two records (owner_issue_x2), the own
// copy's header of each of the slice's pages (threads 0 .. 13; the header-generation writer rule:
// its generation ^ 1 is published) and the thread's four residual_out rows (ld.global.cg). Issued
// by the OWNER loop for the CTA's first task and, for every later task, by the previous task once
// its first barrier hands every thread the next ticket (gd_own_next): the reads are relaxed polls
// of epoch-tagged records (re-read in the task until the tag is this call's epoch), this rank's own
// header copy (written only by this rank's OWNER task of the token) and residual_out rows behind
// the CTA's NORM-completion acquire, so issuing them one task earlier changes no value and no
// ordering.
struct DzOwnPre {
  uint64_t lo[2][kWorld], hi[2][kWorld];
  uint64_t own_lo, own_hi;
  uint2 rw4;
};
__device__ __forceinline__ void dz_owner_issue(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                               int tid, DzOwnPre &pre) {
  constexpr size_t kSrcStride =
      moeb::arena::inbox1_off(0u, 1, 0, 0) - moeb::arena::inbox1_off(0u, 0, 0, 0);
  constexpr int rec1 = (kOwnerRows - 1) / 3;
  const int ra = tid, rb = ra + kConsumerThreads;
  const int nrec = (ra <= rec1 ? 1 : 0) + (rb <= rec1 ? 1 : 0);
  owner_issue_x2(arena + moeb::arena::inbox1_off(epoch, 0, t, ra),
                 arena + moeb::arena::inbox1_off(epoch, 0, t, rb), nrec, kSrcStride, epoch, pre.lo,
                 pre.hi);
  pre.own_lo = 0u;
  pre.own_hi = 0u;
  if (tid < kDownPagesPerSlice)
    ld_rec(a.peers[a.rank] +
               moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(tid) + kMoeAgRecPerPage),
           pre.own_lo, pre.own_hi);
  pre.rw4 = make_uint2(0u, 0u);
  if (4 * tid < kOwnerRows)
    pre.rw4 =
        __ldcg(reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(a.residual_out) +
                                               size_t(t) * kH + size_t(a.rank) * kOwnerRows) +
               tid);
}
// The eight ranks' records of the slice's rows summed (BF16), the slice's all-gather packets into
// every rank's inbox2 slot of this rank (own slot too), then the own slice's hidden / output / aux
// rows (whole-slice task of token t; its first reads in pre, see dz_owner_issue). own_s: smem
// staging of the slice's rows (896 x 2 B) and sign words. tid 0 claims the CTA's next OWNER ticket
// (own_next) at the task's start and, on a middle layer when that claim found no further ticket,
// posts the CTA's exit request (exit_done); otherwise every thread issues the next task's first
// reads into pre right after the task's first barrier, so their latency overlaps this task's packet
// stores.
__device__ __forceinline__ void dz_owner_tok(const Args &a, uint8_t *arena, uint32_t epoch, int t,
                                             uint8_t *own_s, int tid, uint32_t &own_next,
                                             bool early_exit, int n, uint32_t &exit_old,
                                             bool &exit_done, DzOwnPre &pre) {
  constexpr int pg0 = 0, pg1 = kDownPagesPerSlice;
  const int row0 = pg0 * kDownRowsPerPage, row1 = pg1 * kDownRowsPerPage, nrows = row1 - row0;
  const int rec0 = row0 / 3, rec1 = (row1 - 1) / 3;
  uint16_t *hidden = reinterpret_cast<uint16_t *>(own_s);
  uint32_t *signs = reinterpret_cast<uint32_t *>(own_s + kOwnerRows * 2);
  constexpr size_t kSrcStride =
      moeb::arena::inbox1_off(0u, 1, 0, 0) - moeb::arena::inbox1_off(0u, 0, 0, 0);
  const int per_peer = (pg1 - pg0) * kMoeAgPacketRecPerPage;
  // The own copy's header of each of the task's pages (in pre.own_lo, threads 0 .. pages - 1),
  // consumed below, after the RS polls, into the smem word gens[page], which every thread reads
  // after the barrier that follows.
  uint32_t *gens = signs + kOwnerRows / 32;
  static_assert(kOwnerRows * 2 + (kOwnerRows / 32 + kDownPagesPerSlice) * 4 <= 4096,
                "OWNER staging words");
  // tid 0 claims the CTA's next OWNER ticket at the task's start: its atomic returns while the
  // task's RS records are polled, so the exit request below (when the claim found no further
  // ticket) can precede the task's packet stores.
  if (tid == 0)
    own_next = dz_claim(arena, moeb::kCntOwnerTicket);
  // Thread q's four consecutive rows 4 q .. + 3 of the slice range (8-B accesses; off0 and nrows
  // are multiples of 4): their residual_out values (pre.rw4, read with ld.global.cg), their outputs
  // at the end.
  static_assert(kOwnerRows % 4 == 0 && kDownRowsPerPage % 4 == 0 &&
                    kOwnerRows / 4 <= kConsumerThreads,
                "OWNER's four-row groups: one per thread, never across the slice range");
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows + row0;
  const bool has4 = 4 * tid < nrows;
  const uint2 rw4 = pre.rw4;
  {
    const int ra = rec0 + tid, rb = ra + kConsumerThreads;
    const int nrec = (ra <= rec1 ? 1 : 0) + (rb <= rec1 ? 1 : 0);
    if (nrec > 0) {
      float v[2][3];
      owner_poll_sum_x2(arena + moeb::arena::inbox1_off(epoch, 0, t, ra),
                        arena + moeb::arena::inbox1_off(epoch, 0, t, rb), kSrcStride, epoch, pre.lo,
                        pre.hi, v);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (q < nrec) {
          const int r = 3 * (q ? rb : ra);
#pragma unroll
          for (int c = 0; c < 3; ++c)
            if (r + c >= row0 && r + c < row1)
              hidden[r + c - row0] = f32_to_bf16_bits(v[q][c]);
        }
      }
    }
  }
  if (tid < pg1 - pg0)
    gens[tid] = ag_header_generation(pre.own_lo) ^ 1u;
  if (tid == 0)
    gd_own_next = own_next;
  consumer_sync();
  if (tid == 0 && early_exit && int(own_next) >= n) {
    // The claim made at this task's start found no further OWNER ticket: the CTA accesses no
    // per-call word again (the rest of the task writes the peers' inbox2 packets and the hidden /
    // output / aux rows), so tid 0 hands the CTA's kCntExit arrival to the issuing warp now
    // (mbarrier arrive = CTA-scope release, behind the consumer barrier above): that warp's acq_rel
    // arrival overlaps this task's packet stores instead of following them on a consumer warp.
    mbar_arrive(smem_u32(&gd_exit_req));
    exit_done = true;
  }
  {
    // The next task's first reads (every thread read gd_own_next after the barrier above; tid 0
    // rewrites it only at its next task's first barrier, after every thread passed this task's
    // later barrier and the loop's ticket barrier).
    const int tn = int(*reinterpret_cast<volatile uint32_t *>(&gd_own_next));
    if (tn < n)
      dz_owner_issue(a, arena, epoch, tn, tid, pre);
  }
  // The RS records are epoch-tag-polled (a later call's OWNER polls this bank before the sources
  // rewrite it), so their L2 lines are never discarded: they stay in L2 and are written back like
  // any other data.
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
  {
    // Packet windows aligned to the destination's 128-B lines: this owner's packet records of token
    // t start at byte offset moe_inbox2_off(epoch, rank, t, finalize_rec0(pg0)) of every rank's
    // arena, sh records past a line boundary; window j of a peer covers its records 32 j - sh .. +
    // 31 (those of the task's pages), so a warp's 32 16-B stores fill whole lines except at the
    // block's edges. Warp w takes windows v = w, w + 8, ... (peer v / kPubWin, window v % kPubWin).
    // Same records, values and destinations as one record per thread.
    constexpr int kPubWin = (kDownPagesPerSlice * kMoeAgPacketRecPerPage + 7 + 31) / 32;
    const int sh =
        int((moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0)) & 127u) >> 4);
    const int lane = tid & 31, warp = tid >> 5;
    // Fully unrolled (kPubWin windows per warp): the warp's store bursts leave back to back.
    static_assert((kWorld * kPubWin) % kConsumerWarps == 0, "whole windows per warp");
#pragma unroll
    for (int k = 0; k < kWorld * kPubWin / kConsumerWarps; ++k) {
      const int v = warp + kConsumerWarps * k;
      const int remote = v / kPubWin, r = 32 * (v - remote * kPubWin) + lane - sh;
      if (r >= 0 && r < per_peer) {
        const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
        ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                            moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                        rec,
                        reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                        signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch, gens[pl]);
      }
    }
  }
  if (has4) {
    // The same per-row arithmetic (output = BF16(hidden + residual_out)), four rows per 8-B access.
    const uint2 hv = *reinterpret_cast<const uint2 *>(hidden + 4 * tid);
    const uint32_t hw[2] = {hv.x, hv.y}, rw[2] = {rw4.x, rw4.y};
    uint32_t ow[2];
#pragma unroll
    for (int q = 0; q < 2; ++q)
      ow[q] = pack_bf16x2(__fadd_rn(bf16_lo(hw[q]), bf16_lo(rw[q])),
                          __fadd_rn(bf16_hi(hw[q]), bf16_hi(rw[q])));
    const size_t off = off0 + size_t(4 * tid);
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(a.hidden_states) + off) = hv;
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(a.output) + off) =
        make_uint2(ow[0], ow[1]);
    if (a.aux_out != nullptr)
      *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(a.aux_out) + off) =
          make_uint2(ow[0], ow[1]);
  }
  // No closing barrier: the caller's loop-top barrier (the next ticket's broadcast through gd_word)
  // orders every thread's reads of the staging (hidden, signs, gens) before the next task writes
  // them, and every thread read gd_word before this task's first barrier, so tid 0's next write of
  // it cannot overtake a read.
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
    residual[b] =
        __ldcg(reinterpret_cast<const uint4 *>(ro + off[b])); // rows other CTAs' NORM wrote: L2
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
} // namespace dense
} // namespace m3moe
