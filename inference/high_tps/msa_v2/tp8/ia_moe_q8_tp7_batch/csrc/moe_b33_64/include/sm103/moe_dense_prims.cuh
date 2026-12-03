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
// The predecessor wait alone: for threads that issue no async-proxy access after it (the
// consumers' OWNER / TAIL phase: generic loads and stores, record accesses), so no generic ->
// async proxy fence.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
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
// The store carries an L2 evict-first cache policy (a hint only): every record (RS records,
// all-gather packets, route records) is written once per call and read at most once, by its
// consumer's single read or poll.
__device__ __forceinline__ void st_rec(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                       uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\t.reg .b64 "
               "pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 pol, 1.0;\n\tmov.b128 r, {%1, "
               "%2};\n\tst.relaxed.sys.global.L2::cache_hint.b128 [%0], r, pol;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi)
               : "memory");
}
// pol: an L2 cache policy (a hint only): evict-first for every record reader (NORM's attention
// all-gather records, OWNER's RS-record polls and own packet headers, TAIL's packets): each record
// is consumed once per call (a poll re-reads it until its tag matches).
__device__ __forceinline__ uint64_t l2_pol_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st_ef_v2(void *a, uint2 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" ::"l"(a), "r"(v.x), "r"(v.y),
               "l"(pol)
               : "memory");
}
__device__ __forceinline__ void st_ef_v4(void *a, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(a), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void ld_rec(const void *a, uint64_t &lo, uint64_t &hi, uint64_t pol) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.L2::cache_hint.b128 r, [%2], "
               "%3;\n\tmov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a), "l"(pol)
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
// Warp-wide arrival: the side effect by the elected lane (elect.sync, full mask).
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
// Read-only weight bytes (the layer's pages: written by no one during the call) through the
// non-coherent path.
__device__ __forceinline__ uint4 ldg_nc_128(const void *p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_nc_64(const void *p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ldg_nc_32(const void *p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ldg_nc_16(const void *p) {
  uint16_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
// NORM publication mailbox (one shared word, every access an atomic RMW): a consumer thread
// (kNormPoster) posts a token (cas empty -> t, release.cta) after the consumer barrier that follows
// the token's stores; the publisher thread takes it (exch -> empty, acquire.cta) and runs the
// token's publication (release fence at GPU scope, stamp, words). A post kMbRel | i asks the
// publisher for a red.release.gpu +1 on per-call word i (see ds_post_release).
constexpr uint32_t kMbEmpty = 0xffffffffu, kMbEnd = 0xfffffffeu, kMbRel = 0x80000000u;
__device__ __forceinline__ void mb_post(uint32_t *box, uint32_t v) {
  const uint32_t a = smem_u32(box);
  uint32_t old;
  do {
    asm volatile("atom.release.cta.shared::cta.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old)
                 : "r"(a), "r"(kMbEmpty), "r"(v)
                 : "memory");
  } while (old != kMbEmpty);
}
__device__ __forceinline__ uint32_t mb_take(uint32_t *box) {
  const uint32_t a = smem_u32(box);
  for (;;) {
    uint32_t v;
    asm volatile("atom.acquire.cta.shared::cta.exch.b32 %0, [%1], %2;"
                 : "=r"(v)
                 : "r"(a), "r"(kMbEmpty)
                 : "memory");
    if (v != kMbEmpty)
      return v;
    __nanosleep(32);
  }
}
// Invalidates the 128-B line at a (128-B aligned) in L2 without writing it back (its content
// becomes indeterminate); used only after the line's last reader in the call.
__device__ __forceinline__ void discard_l2_line(const void *a) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(a) : "memory");
}
// Byte permute: d.byte i = byte (sel >> 4 i) & 7 of {b, a} (a = bytes 0..3, b = bytes 4..7).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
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
// The gated activation (SwiGLU-OAI) of two tokens from their BF16-rounded gate / up pairs (gp =
// BF16(gate0) | BF16(gate1) << 16, uq likewise): the clamps (gate <= 7, -7 <= up <= 7), then h = (g
// x sigmoid(1.702 g)) x (u + 1) with the whole-range root's sigmoid 1 / (1 + exp(-1.702 g))
// (__fdiv_rn, expf) and RN products on f32x2 pairs: the root's gu_activation, bit for bit.
__device__ __forceinline__ void gu_activation_x2p(uint32_t gp, uint32_t uq, float &h0, float &h1) {
  // The clamps on the BF16 pairs (min / max of BF16 values: the same values as fminf / fmaxf of
  // their FP32 images; 0x40e0 = 7.0, 0xc0e0 = -7.0).
  asm("min.bf16x2 %0, %0, %1;" : "+r"(gp) : "r"(0x40e040e0u));
  asm("max.bf16x2 %0, %0, %1;" : "+r"(uq) : "r"(0xc0e0c0e0u));
  asm("min.bf16x2 %0, %0, %1;" : "+r"(uq) : "r"(0x40e040e0u));
  const float g0 = bf16_lo(gp), g1 = bf16_hi(gp);
  const float u0 = bf16_lo(uq), u1 = bf16_hi(uq);
  const float s0 = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(1.702f, g0))));
  const float s1 = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-__fmul_rn(1.702f, g1))));
  asm("{ .reg .b64 g, s, u, o, gs, tu, r;\n"
      "  mov.b64 g, {%2, %3};\n"
      "  mov.b64 s, {%4, %5};\n"
      "  mov.b64 u, {%6, %7};\n"
      "  mov.b64 o, {%8, %8};\n"
      "  mul.rn.f32x2 gs, g, s;\n"
      "  add.rn.f32x2 tu, u, o;\n"
      "  mul.rn.f32x2 r, gs, tu;\n"
      "  mov.b64 {%0, %1}, r;\n"
      "}"
      : "=f"(h0), "=f"(h1)
      : "f"(g0), "f"(g1), "f"(s0), "f"(s1), "f"(u0), "f"(u1), "f"(1.0f));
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
// z = x + r of one BF16 word pair (its lo / hi elements as one f32x2) and their squares into s
// in the order of norm_sum_sq_quad ((s + lo^2) + hi^2); first: s = lo^2 + hi^2 (0 + lo^2 is lo^2
// exactly: a square is >= +0). The same RN operations per element; z leaves as (lo, hi) pairs, the
// pairing of the normalisation's f32x2 products.
__device__ __forceinline__ void norm_sum_sq_word(uint32_t x, uint32_t r, float &z0, float &z1,
                                                 float &s, bool first) {
  float q0, q1;
  asm("{ .reg .b64 vx, vr, vz, vq;\n"
      "  mov.b64 vx, {%4, %5};\n"
      "  mov.b64 vr, {%6, %7};\n"
      "  add.rn.f32x2 vz, vx, vr;\n"
      "  mul.rn.f32x2 vq, vz, vz;\n"
      "  mov.b64 {%0, %1}, vz;\n"
      "  mov.b64 {%2, %3}, vq;\n"
      "}"
      : "=f"(z0), "=f"(z1), "=f"(q0), "=f"(q1)
      : "f"(bf16_lo(x)), "f"(bf16_hi(x)), "f"(bf16_lo(r)), "f"(bf16_hi(r)));
  s = first ? __fadd_rn(q0, q1) : __fadd_rn(__fadd_rn(s, q0), q1);
}
// E4M3 codes of a BF16 pair scaled by the group's power of two m2 (both halves the exact BF16
// of 2^-e): the bf16x2 product is exact wherever the FP32 product of the BF16 values is a BF16
// normal number, and both are below 2^-10 (E4M3 code 0 under RN) otherwise; then one RN satfinite
// conversion of the pair (lower half -> lower byte, as e4m3x2_from_f32(lo, hi)).
__device__ __forceinline__ uint32_t e4m3x2_scaled_bf16x2(uint32_t w, uint32_t m2) {
  uint32_t y;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(w), "r"(m2));
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(r) : "r"(y));
  return r;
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
// An h record of the arena's format ({x, y, z, epoch}, one 16-B store; the FP32 h records are an
// output for the validation of the MoE numerics, no phase of this kernel reads them), with an L2
// evict-first cache policy (a hint only: no one reads the records during the call, so they should
// not displace lines the call still reads).
__device__ __forceinline__ void routed_act_store(void *dst, float x, float y, float z,
                                                 uint32_t epoch) {
  const uint64_t lo = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  const uint64_t hi = uint64_t(__float_as_uint(z)) | (uint64_t(epoch) << 32);
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; .reg .b64 pol; "
               "createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
               "st.relaxed.gpu.global.L2::cache_hint.b128 [%0], r, pol; }" ::"l"(dst),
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
// tcgen05.cp / tcgen05.mma / tcgen05.commit issued by the calling thread (single-thread
// instructions; the MMA-issuing warp runs them on the lane that elect_one selects once per stage).
// One lane of the (converged) warp: elect.sync over the full mask.
__device__ __forceinline__ bool elect_one() {
  uint32_t pred = 0u;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(pred));
  return pred != 0u;
}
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
__shared__ __align__(8) uint64_t
    gd_nin_bar[3]; // NORM: residual row buffers 2 / 1 (token pipeline), gamma row
__shared__ __align__(8) uint64_t gd_tfull_bar[2];
__shared__ __align__(8) uint64_t gd_tfree_bar[2];
__shared__
    __align__(8) uint64_t gd_norm_bar; // this CTA's consumers left NORM (the stage pool is free)
constexpr int kDsBufMax = 6;           // stage buffers at most (barrier slots)
constexpr uint32_t kDsBarStride = 8u * uint32_t(kDsBufMax);
__shared__ __align__(
    8) uint64_t gd_bar[3 * kDsBufMax]; // full[], second slots, mdone[]: see moe_dense_body.cuh
__shared__
    __align__(8) uint64_t gd_ready[4]; // TMEM / sfa staging buffer ta prepared (8 consumer warps)
__shared__
    __align__(8) uint64_t gd_mdt[4]; // initialised, unused (one commit per stage, on mdone[b])
// Stage descriptors for the MMA-issuing warp, one per GU ring buffer: kind (kStageGu with the
// unit's stage count in bits 16.., or kStageSwitch), the MMA N, whether the stage's first MMA
// accumulates; the Down ring's descriptors are packed words in gd_stage[3] (moe_dense_body.cuh).
// Written by the producer before its arrival on full[b]; .pad of gd_stage[0] is the publisher
// thread's mailbox.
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
      __nanosleep(32);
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
constexpr uint32_t kNormXOff = 0;                    // x row (BF16)
constexpr uint32_t kNormResOff = uint32_t(kH) * 2;   // residual row
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4; // gamma
constexpr uint32_t kNormRedOff = uint32_t(kH) * 6;   // reduction words [40] f32
constexpr uint32_t kNormEnd = kNormRedOff + 256u;
constexpr int kNormRecs = ia::kAgRecPerTok;
constexpr int kNormRecPer = (kWorld * kNormRecs + kConsumerThreads - 1) / kConsumerThreads;
// The thread's NORM records (record i = tid + 256 j of a token's kWorld x kNormRecs): their
// per-call address part (the token's part is t x kNormTokStride: the IA inbox2 is token-major),
// their x-row element and kind, decoded once per call.
constexpr size_t kNormTokStride = ia::inbox2_off(0u, 0, 1, 0) - ia::inbox2_off(0u, 0, 0, 0);
static_assert(ia::inbox2_off(1u, 7, 511, 167) ==
                      ia::inbox2_off(1u, 7, 0, 167) + 511 * kNormTokStride &&
                  ia::inbox2_off(0u, 3, 300, 5) ==
                      ia::inbox2_off(0u, 3, 0, 5) + 300 * kNormTokStride &&
                  ia::inbox2_off(1u, 0, 1, 0) - ia::inbox2_off(1u, 0, 0, 0) == kNormTokStride,
              "token-major IA inbox2 records");
struct NormRecs {
  const uint8_t *rp[kNormRecPer]; // a.ia_arena + inbox2_off(epoch, owner, 0, r)
  int elem[kNormRecPer];          // x-row element of the record's first value
  uint32_t valid, full, other;    // bit j: record j exists / holds three words / is another owner's
};
__device__ __forceinline__ void dz_norm_recs_init(const Args &a, uint32_t epoch, int tid,
                                                  NormRecs &nr) {
  nr.valid = nr.full = nr.other = 0u;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int owner = i / kNormRecs, r = i - owner * kNormRecs, g = r / ia::kAgRecPerGroup;
    nr.rp[j] = a.ia_arena + ia::inbox2_off(epoch, owner < kWorld ? owner : 0, 0, r);
    nr.elem[j] = owner * ia::kOwnerRows + g * 32 + (r - g * ia::kAgRecPerGroup) * 6;
    if (i < kWorld * kNormRecs) {
      nr.valid |= 1u << j;
      if (r % ia::kAgRecPerGroup != ia::kAgRecPerGroup - 1)
        nr.full |= 1u << j;
      if (owner != a.rank)
        nr.other |= 1u << j;
    }
  }
}
__device__ __forceinline__ void dz_norm_row_issue2(const NormRecs &nr, int t,
                                                   uint64_t (&lo)[kNormRecPer],
                                                   uint64_t (&hi)[kNormRecPer]) {
  const size_t to = size_t(t) * kNormTokStride;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j)
    if ((nr.valid >> j) & 1u)
      ld_rec(nr.rp[j] + to, lo[j], hi[j], l2_pol_first());
}
// Re-polls the records whose tag is not this call's epoch, then the x row into smem (and, on the
// call's last layer, the other owners' slices into attn_out), with the records decoded once per
// call (NormRecs).
__device__ __forceinline__ void dz_norm_row_finish2(const Args &a, const NormRecs &nr,
                                                    uint32_t epoch, int t, uint8_t *smem,
                                                    uint32_t x_off, bool out_slices,
                                                    uint64_t (&lo)[kNormRecPer],
                                                    uint64_t (&hi)[kNormRecPer]) {
  const size_t to = size_t(t) * kNormTokStride;
  uint32_t pending = nr.valid;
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
        ld_rec(nr.rp[j] + to, lo[j], hi[j], l2_pol_first());
    pending = miss;
  }
  uint16_t *ao = reinterpret_cast<uint16_t *>(a.attn_out) + size_t(t) * kH;
#pragma unroll
  for (int j = 0; j < kNormRecPer; ++j) {
    if ((nr.valid >> j) & 1u) {
      uint32_t *dst = reinterpret_cast<uint32_t *>(smem + x_off + nr.elem[j] * 2);
      const bool full = (nr.full >> j) & 1u;
      dst[0] = uint32_t(lo[j]);
      if (full) {
        dst[1] = uint32_t(lo[j] >> 32);
        dst[2] = uint32_t(hi[j]);
      }
      if (out_slices && ((nr.other >> j) & 1u)) {
        uint32_t *d2 = reinterpret_cast<uint32_t *>(ao + nr.elem[j]);
        d2[0] = uint32_t(lo[j]);
        if (full) {
          d2[1] = uint32_t(lo[j] >> 32);
          d2[2] = uint32_t(hi[j]);
        }
      }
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
        ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src], l2_pol_first());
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
          ld_rec((q ? base1 : base0) + src * stride, lo[q][src], hi[q][src], l2_pol_first());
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
// The packet records of a peer (one run of per_peer <= 126 records) are written in 32-record warp
// windows aligned to the destination's 128-B lines: window w covers run records al - 32 + 32 w .. +
// 31 (al: the first record that starts a line), w = 0 .. kOwnPubWin - 1; a warp takes tasks (peer,
// window) warp, warp + 8, .. of kWorld x kOwnPubWin.
constexpr int kOwnPubWin = 5;
static_assert(
    kDownPagesPerSlice * kMoeAgPacketRecPerPage + 7 <= 32 * kOwnPubWin &&
        (kWorld * kOwnPubWin) % kConsumerWarps == 0 && kConsumerWarps % kOwnPubWin != 0 &&
        kWorld * kOwnPubWin / kConsumerWarps == kOwnPubWin,
    "five aligned windows cover a peer's packet run; each warp meets every window index once");
static_assert(moeb::kRsRecPerSlice <= 2 * kConsumerThreads, "two OWNER records per thread at most");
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
  const int lane = tid & 31, warp = tid >> 5;
  // The run's line phase (every arena has the same layout and 256-B aligned base): record r of the
  // run starts a 128-B line when r = al (mod 8).
  const int al =
      int((8u - uint32_t((reinterpret_cast<uintptr_t>(
                              a.peers[a.rank] +
                              moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0))) >>
                          4) &
                         7u)) &
          7u);
  // The own copy's header of each page (the header-generation rule), loaded once per page by thread
  // pl < pages: its generation bit into the smem word gen_s bit pl (zeroed by thread 0, the bits
  // set after the barrier that follows), read by the publishing threads after the task's first
  // barrier.
  uint32_t *gen_s = signs + kOwnerRows / 32;
  static_assert(kOwnerRows * 2 + (kOwnerRows / 32 + 1) * 4 + 128 <= kNormEnd,
                "OWNER staging (hidden, signs, generations)");
  uint64_t own_lo = 0u, own_hi = 0u;
  if (tid < pg1 - pg0)
    ld_rec(a.peers[a.rank] + moeb::arena::moe_inbox2_off(
                                 epoch, a.rank, t, finalize_rec0(pg0 + tid) + kMoeAgRecPerPage),
           own_lo, own_hi, l2_pol_first());
  if (tid == 0)
    *gen_s = 0u;
  // Rows 4 tid .. 4 tid + 3 of the pages (one 8-B access per row quad; the slice offset is a
  // multiple of 4 rows).
  const size_t off0 = size_t(t) * kH + size_t(a.rank) * kOwnerRows + row0;
  static_assert(kOwnerRows % 4 == 0 && kDownRowsPerPage % 4 == 0 && kH % 4 == 0 &&
                    kOwnerRows <= 4 * kConsumerThreads,
                "8-B row quads of the owner slice");
  const bool rown = 4 * tid < nrows;
  uint2 rw = make_uint2(0u, 0u);
  if (rown) {
    // residual_out's own-slice rows of t: their only read in the call (evict-first L2 policy, a
    // hint only).
    asm("ld.global.cg.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(rw.x), "=r"(rw.y)
        : "l"(reinterpret_cast<const unsigned short *>(a.residual_out) + off0 + 4 * tid),
          "l"(l2_pol_first()));
  }
  {
    const int ra = rec0 + tid, rb = ra + kConsumerThreads;
    const int nrec = (ra <= rec1 ? 1 : 0) + (rb <= rec1 ? 1 : 0);
    if (nrec > 0) {
      float v[2][3];
      owner_poll_sum_x2(arena + moeb::arena::inbox1_off(epoch, 0, t, ra),
                        arena + moeb::arena::inbox1_off(epoch, 0, t, rb), nrec, kSrcStride, epoch,
                        v);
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
  consumer_sync();
  if (tid < pg1 - pg0 && ag_header_generation(own_lo) != 0u)
    atomicOr(gen_s, 1u << tid);
  // The sign word of each 32-row group g holds the signs of rows 32 g + 7, + 15, + 23, + 31 (bit 0
  // .. 3): the last row of the row quads of the odd threads 8 g' + 1, + 3, + 5, + 7 of the warp's
  // four groups g'.
  const uint2 hv = rown ? *reinterpret_cast<const uint2 *>(hidden + 4 * tid) : make_uint2(0u, 0u);
  {
    const uint32_t m = __ballot_sync(0xffffffffu, (tid & 1) ? (hv.y >> 31) & 1u : 0u);
    if ((lane & 7) == 0 && rown) {
      const uint32_t b = m >> (lane & ~7);
      signs[tid >> 3] = ((b >> 1) & 1u) | ((b >> 2) & 2u) | ((b >> 3) & 4u) | ((b >> 4) & 8u);
    }
  }
  consumer_sync();
  const uint32_t gen = *gen_s; // the pages' own-copy header generations (bit pl)
#pragma unroll
  for (int i = 0; i < kWorld * kOwnPubWin / kConsumerWarps; ++i) {
    // peers visited in an order rotated by the token as well as the rank (the same packets)
    const int v = warp + kConsumerWarps * i, remote = (v / kOwnPubWin + t) & (kWorld - 1),
              w = v % kOwnPubWin;
    const int r = al - 32 + 32 * w + lane;
    if (r >= 0 && r < per_peer) {
      const int pl = r / kMoeAgPacketRecPerPage, rec = r - pl * kMoeAgPacketRecPerPage;
      ag_page_publish(a.peers[(a.rank + 1 + remote) & (kWorld - 1)] +
                          moeb::arena::moe_inbox2_off(epoch, a.rank, t, finalize_rec0(pg0 + pl)),
                      rec, reinterpret_cast<const uint32_t *>(hidden) + pl * (kDownRowsPerPage / 2),
                      signs[2 * pl] | (signs[2 * pl + 1] << 4), epoch, ((gen >> pl) & 1u) ^ 1u);
    }
  }
  if (rown) {
    // hidden, output = BF16(hidden + residual) per element (RN, as one row at a time), aux =
    // output.
    const size_t off = off0 + 4 * size_t(tid);
    const uint2 ov = make_uint2(pack_bf16x2(__fadd_rn(bf16_lo(hv.x), bf16_lo(rw.x)),
                                            __fadd_rn(bf16_hi(hv.x), bf16_hi(rw.x))),
                                pack_bf16x2(__fadd_rn(bf16_lo(hv.y), bf16_lo(rw.y)),
                                            __fadd_rn(bf16_hi(hv.y), bf16_hi(rw.y))));
    // hidden / output / aux: written once and read by no one during the call (evict-first L2
    // policy, a hint only).
    const uint64_t wpol = l2_pol_first();
    st_ef_v2(reinterpret_cast<uint16_t *>(a.hidden_states) + off, hv, wpol);
    st_ef_v2(reinterpret_cast<uint16_t *>(a.output) + off, ov, wpol);
    if (a.aux_out != nullptr)
      st_ef_v2(reinterpret_cast<uint16_t *>(a.aux_out) + off, ov, wpol);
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
    // L2-coherent (other CTAs' NORM rows), their only read in the call: evict-first L2 policy (a
    // hint only).
    asm("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(residual[b].x), "=r"(residual[b].y), "=r"(residual[b].z), "=r"(residual[b].w)
        : "l"(ro + off[b]), "l"(l2_pol_first()));
    ld_rec(src[b], lo[b], hi[b], l2_pol_first());
    ld_rec(header[b], hlo[b], hhi[b], l2_pol_first());
  }
  for (;;) {
    bool miss = false;
#pragma unroll
    for (int b = 0; b < kTailBatch; ++b) {
      if (uint32_t(hhi[b] >> 32) != epoch) {
        ld_rec(header[b], hlo[b], hhi[b], l2_pol_first());
        miss = true;
      } else if (uint32_t(hi[b] >> 63) != ag_header_generation(hlo[b])) {
        ld_rec(src[b], lo[b], hi[b], l2_pol_first());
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
      // hidden / output / aux: written once and read by no one during the call (evict-first L2
      // policy, a hint).
      const uint64_t wpol = l2_pol_first();
      st_ef_v4(hs + off[b], make_uint4(w[0], w[1], w[2], w[3]), wpol);
      st_ef_v4(out + off[b], make_uint4(ow[0], ow[1], ow[2], ow[3]), wpol);
      if (a.aux_out != nullptr)
        st_ef_v4(reinterpret_cast<uint8_t *>(a.aux_out) + size_t(t) * kH * 2 + off[b],
                 make_uint4(ow[0], ow[1], ow[2], ow[3]), wpol);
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
