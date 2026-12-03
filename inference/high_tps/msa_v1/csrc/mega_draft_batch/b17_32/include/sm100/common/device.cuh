#pragma once
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"
#include <cuda_bf16.h>

// Synchronization, TMA and tcgen05 primitives (those of the mega MoE's MXFP8 shared expert).
namespace DRAFT_NS::kernels {

__device__ __forceinline__ uint32_t smem_address(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint8_t *own_arena(Args const &a) { return a.arena[a.rank]; }
__device__ __forceinline__ uint32_t *line(uint8_t *arena, size_t offset, int index) {
  return reinterpret_cast<uint32_t *>(arena + offset + size_t(index) * kLine);
}

// ----- flags: every value is a call generation (or a multiple of it); compares are wrap-safe -----
__device__ __forceinline__ uint32_t load_acquire_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t load_acquire_sys(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t load_relaxed_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void store_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void store_relaxed_sys(uint32_t *p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_relaxed_sys(uint32_t *p, uint32_t v) {
  asm volatile("red.relaxed.sys.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}

// ----- LL words: four BF16 values form ONE 8-byte element (single-copy atomic: st / ld .b64,
// morally strong at system scope), each value stored XOR 0x7fff, so a written element has no zero
// 16-bit lane (0x7fff, the one value that would map to zero, is a NaN and is written as the NaN
// 0x7fc0). An inbox element is zero until written: the reader polls it until no lane is zero, then
// resets it to zero (the arena starts zeroed); the next write of the element follows the reset
// through the phase's system-scope publication. -----
__device__ __forceinline__ uint32_t ll_lanes(uint32_t pair) {
  uint32_t const lo = pair & 0xffffu, hi = pair >> 16;
  return ((lo == 0x7fffu ? 0x7fc0u : lo) | ((hi == 0x7fffu ? 0x7fc0u : hi) << 16)) ^ 0x7fff7fffu;
}
// two BF16 pairs (lo in bits 0-15 of each) as one LL element
__device__ __forceinline__ void st_ll(void *p, uint32_t lo, uint32_t hi) {
  uint64_t const e = uint64_t(ll_lanes(lo)) | (uint64_t(ll_lanes(hi)) << 32);
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(e) : "memory");
}
__device__ __forceinline__ uint64_t ld_ll(void const *p) {
  uint64_t e;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(e) : "l"(p) : "memory");
  return e;
}
// every 16-bit lane of the element written
__device__ __forceinline__ bool ll_ready(uint64_t e) {
  return ((e - 0x0001000100010001ull) & ~e & 0x8000800080008000ull) == 0;
}
// the zero-lane detector of several elements accumulated (OR), tested once: ll_any_zero(z) iff some
// lane is unwritten
__device__ __forceinline__ uint64_t ll_zero_bits(uint64_t e) {
  return (e - 0x0001000100010001ull) & ~e;
}
__device__ __forceinline__ bool ll_all_ready(uint64_t z) {
  return (z & 0x8000800080008000ull) == 0;
}
// the element's two BF16 pairs
__device__ __forceinline__ uint2 ll_value(uint64_t e) {
  return make_uint2(uint32_t(e) ^ 0x7fff7fffu, uint32_t(e >> 32) ^ 0x7fff7fffu);
}
__device__ __forceinline__ void ll_reset(void *p) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(0ull) : "memory");
}
// ----- self-validating words (the all-gather inboxes): one 64-bit element of four BF16 values,
// stored complemented so that a written word is never 0 (all four values 0xFFFF, a NaN pattern, are
// stored as canonical NaNs instead); the owner polls its words until non-zero and stores them back
// to 0 once read, so every word a call writes is consumed and cleared in the same call (morally
// strong .b64 accesses only) -----
__device__ __forceinline__ void st_sv(void *p, uint32_t lo, uint32_t hi) {
  uint64_t d = uint64_t(lo) | (uint64_t(hi) << 32);
  d = d == ~0ull ? 0x7fff7fff7fff7fffull : d;
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(~d) : "memory");
}
__device__ __forceinline__ uint64_t ld_sv(void const *p) {
  uint64_t w;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(w) : "l"(p));
  return w;
}
__device__ __forceinline__ void clear_sv(void *p) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(0ull) : "memory");
}
// ----- self-validating FP32 partial words (the GEMM units' split-K partials): each FP32 value is
// ONE 32-bit word, stored complemented (st.relaxed.gpu, morally strong) so a written word is never
// 0 (the NaN 0xffffffff, whose complement is 0, is stored as the NaN 0x7fffffff instead). The
// reader polls its words as 32-bit elements (ld_gemm_partial4 / ld_gemm_partial2) and validates
// every 32-bit word on its own (no word vouches for another), then stores them back to 0: every
// word a call writes is read and zeroed back in the same call. -----
__device__ __forceinline__ void st_partial(float *p, float v) {
  uint32_t const b = __float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p),
               "r"(b == 0xffffffffu ? 0x80000000u : ~b)
               : "memory");
}
// the self-validating word of one FP32 value
__device__ __forceinline__ uint32_t partial_word(float v) {
  uint32_t const b = __float_as_uint(v);
  return b == 0xffffffffu ? 0x80000000u : ~b;
}
// four values (16-byte aligned) as four self-validating words, stored as two 64-bit elements
__device__ __forceinline__ void st_partial4(float *p, float4 v) {
  uint64_t const lo = uint64_t(partial_word(v.x)) | (uint64_t(partial_word(v.y)) << 32);
  uint64_t const hi = uint64_t(partial_word(v.z)) | (uint64_t(partial_word(v.w)) << 32);
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(lo), "l"(hi)
               : "memory");
}
// two values (8-byte aligned) as two self-validating words, stored as one 64-bit element
__device__ __forceinline__ void st_partial2(float *p, float2 v) {
  uint64_t const w = uint64_t(partial_word(v.x)) | (uint64_t(partial_word(v.y)) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(w) : "memory");
}
// four words (16-byte aligned) as two 64-bit elements
__device__ __forceinline__ uint4 ld_partial4(float const *p) {
  uint64_t lo, hi;
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];"
               : "=l"(lo), "=l"(hi)
               : "l"(p)
               : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
// two words (8-byte aligned) as one 64-bit element
__device__ __forceinline__ uint2 ld_partial2(float const *p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return make_uint2(uint32_t(v), uint32_t(v >> 32));
}
// The GEMM units' split-K partial words are written one 32-bit word per lane (st_partial): their
// polls read 32-bit elements, each overlapping exactly one writer's st.relaxed.gpu.b32 (the same
// element size as the store: morally strong, so the zero-back is ordered after it). (The attention
// partials / stats are 64-bit elements: ld_partial4 / 2.)
__device__ __forceinline__ uint4 ld_gemm_partial4(float const *p) {
  uint4 w;
  asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(w.x), "=r"(w.y)
               : "l"(p)
               : "memory");
  asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(w.z), "=r"(w.w)
               : "l"(p + 2)
               : "memory");
  return w;
}
__device__ __forceinline__ uint2 ld_gemm_partial2(float const *p) {
  uint2 w;
  asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];"
               : "=r"(w.x), "=r"(w.y)
               : "l"(p)
               : "memory");
  return w;
}
__device__ __forceinline__ bool partial_ready(uint4 w) {
  return w.x != 0u && w.y != 0u && w.z != 0u && w.w != 0u;
}
__device__ __forceinline__ bool partial_ready(uint2 w) { return w.x != 0u && w.y != 0u; }
// the readiness of several words accumulated as their unsigned minimum (a word is written iff it is
// non-zero)
__device__ __forceinline__ uint32_t partial_min(uint32_t m, uint4 w) {
  return min(min(m, min(w.x, w.y)), min(w.z, w.w));
}
__device__ __forceinline__ uint32_t partial_min(uint32_t m, uint2 w) {
  return min(m, min(w.x, w.y));
}
__device__ __forceinline__ float partial_value(uint32_t w) { return __uint_as_float(~w); }
__device__ __forceinline__ float4 partial_value(uint4 w) {
  return make_float4(partial_value(w.x), partial_value(w.y), partial_value(w.z),
                     partial_value(w.w));
}
__device__ __forceinline__ void clear_partial4(float *p) {
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(0ull), "l"(0ull)
               : "memory");
}
__device__ __forceinline__ void clear_partial2(float *p) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(0ull) : "memory");
}
__device__ __forceinline__ uint32_t load_relaxed_sys(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Waits spin until their producer arrives (a rank may legally be late): no time bound on any wait.
// A counter not yet at its target is polled with relaxed loads (no acquire per poll); once a poll
// sees it there, one acquire load (the counter only grows: it reads a value at or past the target)
// orders the caller's later accesses.
__device__ __forceinline__ void wait_gpu(uint32_t const *p, uint32_t target) {
  if (int32_t(load_acquire_gpu(p) - target) >= 0)
    return;
  while (int32_t(load_relaxed_gpu(p) - target) < 0) {
  }
  (void)load_acquire_gpu(p);
}
__device__ __forceinline__ void wait_sys(uint32_t const *p, uint32_t target) {
  if (int32_t(load_acquire_sys(p) - target) >= 0)
    return;
  while (int32_t(load_relaxed_sys(p) - target) < 0) {
  }
  (void)load_acquire_sys(p);
}

// ----- CTA barriers -----
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
__device__ __forceinline__ void producer_sync() { asm volatile("bar.sync 2,128;" ::: "memory"); }
__device__ __forceinline__ void epilogue_sync() { asm volatile("bar.sync 3,128;" ::: "memory"); }
// attention: the four softmax warps (consumer warps 0-3)
__device__ __forceinline__ void softmax_sync() { asm volatile("bar.sync 4,128;" ::: "memory"); }
// once per call: the consumers' request table (fill_control, attention_plan) to the producer warps
// 1-3 that read it
constexpr int kTableThreads = kConsumers + 96;
__device__ __forceinline__ void table_arrive() {
  asm volatile("bar.arrive 5,%0;" ::"n"(kTableThreads) : "memory");
}
__device__ __forceinline__ void table_sync() {
  asm volatile("bar.sync 5,%0;" ::"n"(kTableThreads) : "memory");
}
// once per TP4 boundary: the consumers' clears of the boundary's inbox words (bar.arrive: no wait)
// to producer warp 3, which publishes them at system scope off the critical path (the system fence
// stalls the warp that issues it). Barrier 6 (kPhDone1) or 7 (kPhDone2): consecutive arrivals at
// one barrier are a whole layer apart.
constexpr int kDoneThreads = kConsumers + 32;
__device__ __forceinline__ void done_arrive(bool second) {
  if (second)
    asm volatile("bar.arrive 7,%0;" ::"n"(kDoneThreads) : "memory");
  else
    asm volatile("bar.arrive 6,%0;" ::"n"(kDoneThreads) : "memory");
}
__device__ __forceinline__ void done_sync(bool second) {
  if (second)
    asm volatile("bar.sync 7,%0;" ::"n"(kDoneThreads) : "memory");
  else
    asm volatile("bar.sync 6,%0;" ::"n"(kDoneThreads) : "memory");
}
// bar.sync orders every participant's prior global writes into the leader's causality chain; the
// leader's GPU-scope release publishes that chain.
__device__ __forceinline__ void publish_consumers(uint32_t *p, uint32_t generation) {
  consumer_sync();
  if (threadIdx.x == 0)
    store_release_gpu(p, generation);
}
__device__ __forceinline__ void publish_epilogue(uint32_t *p, uint32_t generation) {
  epilogue_sync();
  if (threadIdx.x == 0)
    store_release_gpu(p, generation);
}

// ----- mbarriers -----
__device__ __forceinline__ void init_bar(uint32_t p, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(p), "r"(count) : "memory");
}
__device__ __forceinline__ void wait_bar(uint32_t p, uint32_t phase) {
  asm volatile("{ .reg .pred done; again: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
               "done,[%0],%1; @!done bra again; }" ::"r"(p),
               "r"(phase)
               : "memory");
}
__device__ __forceinline__ void arrive_bar(uint32_t p, int count = 1) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(count)
               : "memory");
}
__device__ __forceinline__ void expect_bytes(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],%1;" ::"r"(barrier),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void expect_page(uint32_t barrier, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0],%1;" ::"r"(barrier), "r"(bytes)
               : "memory");
}

// ----- TMA -----
__device__ __forceinline__ void prefetch_map(CUtensorMap const *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}
// Single-use weight streams are evict_first: they must not displace the L2 working set of the
// layer.
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ void tma_load_5d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            int c2, int c3, int c4, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier),
               "l"(evict_first_policy())
               : "memory");
}
// L2 prefetches of a weight page (the GEMM phases then read it from L2)
__device__ __forceinline__ void tma_prefetch_3d(CUtensorMap const *map, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0,{%1,%2,%3}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}
__device__ __forceinline__ void tma_prefetch_5d(CUtensorMap const *map, int c0, int c1, int c2,
                                                int c3, int c4) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
               : "memory");
}
// the 128-byte line of `p` into L2 (a load-store unit hint: nothing waits for it)
__device__ __forceinline__ void prefetch_l2(void const *p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory");
}
// `bytes` (a multiple of 16, both addresses 16-byte aligned) from global to shared memory,
// completing on the mbarrier's transaction count
__device__ __forceinline__ void bulk_load(void *dst, void const *src, uint32_t bytes,
                                          uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(smem_address(dst)),
      "l"(src), "r"(bytes), "r"(barrier)
      : "memory");
}
__device__ __forceinline__ void tma_load_2d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3}],[%4];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ void tma_load_3d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            int c2, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3,%4}],[%5];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ void tma_load_3d_ef(void *dst, CUtensorMap const *map, int c0, int c1,
                                               int c2, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4}],[%5],%6;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier), "l"(evict_first_policy())
               : "memory");
}

// ----- tcgen05 -----
__device__ __forceinline__ uint64_t desc_encode(uint64_t x) { return (x & 0x3ffffull) >> 4; }
// K-major E4M3 rows with 128-byte swizzle, identically for A and B.
__device__ __forceinline__ uint64_t value_desc(void const *p) {
  return desc_encode(smem_address(p)) | (desc_encode(16) << 16) | (desc_encode(8 * 128) << 32) |
         (1ull << 46) | (2ull << 61);
}
// MN-major BF16 rows with 128-byte swizzle (a [K rows][64 MN] page per 64 MN values, `page` bytes
// apart; eight K rows per 1024-byte group): the B operand V [keys][dims] of P V without a
// transpose.
__device__ __forceinline__ uint64_t value_desc_mn(void const *p, uint32_t page) {
  return desc_encode(smem_address(p)) | (desc_encode(page) << 16) | (desc_encode(8 * 128) << 32) |
         (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint64_t scale_desc(void const *p) {
  return desc_encode(smem_address(p)) | (desc_encode(16) << 16) | (desc_encode(8 * 16) << 32) |
         (1ull << 46);
}
__device__ __forceinline__ void tmem_alloc(uint32_t shared_destination, int columns) {
  asm volatile(
      "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(shared_destination),
      "r"(columns)
      : "memory");
}
__device__ __forceinline__ void tmem_free(uint32_t base, int columns) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(base), "r"(columns)
               : "memory");
}
__device__ __forceinline__ void tmem_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ bool elect_one() {
  uint32_t selected;
  asm volatile("{ .reg .pred p; elect.sync _|p,0xffffffff; selp.u32 %0,1,0,p; }"
               : "=r"(selected)::"memory");
  return selected != 0;
}
__device__ __forceinline__ void tc_commit(uint32_t barrier) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(barrier)
      : "memory");
}
__device__ __forceinline__ void copy_scales(uint32_t destination, uint64_t descriptor) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(destination),
               "l"(descriptor)
               : "memory");
}
// E4M3 x E4M3, independent raw UE8M0 scales (scale byte `scale_byte` of each 32-bit scale word),
// M128 x N x K32 (N a multiple of 16 up to 256, a runtime field of the instruction descriptor),
// FP32 accumulator in TMEM.
__device__ __forceinline__ void mma_mxf8(uint32_t accumulator, uint64_t a_desc, uint64_t b_desc,
                                         uint32_t sfa, uint32_t sfb, bool accumulate,
                                         uint32_t scale_byte, int n) {
  uint32_t const descriptor =
      (uint32_t(n >> 3) << 17) | (1u << 23) | (1u << 27) | (scale_byte << 29) | (scale_byte << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], %1, %2, %3, [%4], [%5], p; }" ::"r"(accumulator),
               "l"(a_desc), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}
__device__ __forceinline__ void load_acc8(uint32_t address, float (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void load_acc16(uint32_t address, float (&v)[16]) {
  float lo[8], hi[8];
  load_acc8(address, lo);
  load_acc8(address + 8, hi);
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = lo[i];
    v[8 + i] = hi[i];
  }
}
// 16 columns without the wait (the caller waits once for several loads)
__device__ __forceinline__ void load_acc16_nowait(uint32_t address, float (&v)[16]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void load_acc32(uint32_t address, float (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
                 "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
                 "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
                 "=f"(v[31])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void store_acc32(uint32_t address, float const (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
      "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]),
      "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]), "f"(v[14]), "f"(v[15]),
      "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]), "f"(v[21]), "f"(v[22]),
      "f"(v[23]), "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]), "f"(v[28]), "f"(v[29]),
      "f"(v[30]), "f"(v[31])
      : "memory");
}
// BF16 x BF16 with A in TMEM (lane m = row m, two K values per column), B by descriptor, FP32
// accumulator in TMEM.
__device__ __forceinline__ void mma_bf16_ts(uint32_t accumulator, uint32_t a_tmem, uint64_t b_desc,
                                            uint32_t idesc, bool accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
               "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p; }" ::"r"(accumulator),
               "r"(a_tmem), "l"(b_desc), "r"(idesc), "r"(int(accumulate))
               : "memory");
}
// 32 columns of the warp's 32 lanes (no wait).
__device__ __forceinline__ void tmem_ld32(uint32_t address, uint32_t (&v)[32]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
                 "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]),
                 "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]), "=r"(v[17]), "=r"(v[18]),
                 "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
                 "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]),
                 "=r"(v[31])
               : "r"(address)
               : "memory");
}
__device__ __forceinline__ void tmem_st32(uint32_t address, uint32_t const (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
      "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
      "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]),
      "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]),
      "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]),
      "r"(v[30]), "r"(v[31])
      : "memory");
}
__device__ __forceinline__ void tc_before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc_after_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tmem_wait_ld() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void tmem_wait_st() {
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void store_tmem8(uint32_t address, uint32_t x0, uint32_t y0, uint32_t z0,
                                            uint32_t w0, uint32_t x1, uint32_t y1, uint32_t z1,
                                            uint32_t w1) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address),
      "r"(x0), "r"(y0), "r"(z0), "r"(w0), "r"(x1), "r"(y1), "r"(z1), "r"(w1)
      : "memory");
}

// BF16 x BF16 (K-major SW128 operands), M128 x N x K16, FP32 accumulator in TMEM.
__host__ __device__ constexpr uint32_t bf16_idesc(int m, int n) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (uint32_t(m >> 4) << 24);
}
__device__ __forceinline__ void mma_bf16_tc(uint32_t accumulator, uint64_t a_desc, uint64_t b_desc,
                                            uint32_t idesc, bool accumulate) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0; "
               "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }" ::"r"(accumulator),
               "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(int(accumulate))
               : "memory");
}
__device__ __forceinline__ void store_acc16(uint32_t address, float const (&v)[16]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address),
               "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]),
               "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]),
               "f"(v[14]), "f"(v[15])
               : "memory");
}
// The 16-byte chunk `chunk` of row `row` of a K-major SW128 page (128-byte rows).
__device__ __forceinline__ uint32_t sw128(int row, int chunk) {
  return uint32_t(row * 128 + ((chunk ^ (row & 7)) << 4));
}

// ----- numerics (the draft's SGLang operators; exact IEEE unless noted) -----
__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t f2bf(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// Two FP32 values to a BF16 pair (lo in bits 0-15), RNE.
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// MXFP8 scale of a 32-value group: the smallest power of two that brings amax within 448 (SGLang's
// MXFP8 quantizers); returns the UE8M0 code and the exact inverse scale.
__device__ __forceinline__ int e8m0_from_amax(float amax, float *inv) {
  int const bits = __float_as_int(amax);
  int const e0 = ((bits >> 23) & 0xff) - 135;
  float const threshold = __int_as_float(((e0 + 135) << 23) | 0x600000);
  int e = e0 + (amax > threshold ? 1 : 0);
  e = e < -127 ? -127 : e;
  *inv = __int_as_float((127 - e) << 23);
  return e + 127;
}
// Two values to E4M3 (RNE, saturating): lo in bits 0-7, hi in bits 8-15.
__device__ __forceinline__ uint32_t to_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// The panel offset of row n, group g (of K) in an activation scale buffer [K / 128][kParts][512].
__device__ __forceinline__ size_t panel_offset(int n, int g) {
  int const page = g >> 2, part = n >> 7, local = n & 127;
  return (size_t(page) * kParts + part) * 512 + (local & 31) * 16 + (local >> 5) * 4 + (g & 3);
}
// MXFP8 quantization of one 32-value group held as eight values per lane by four consecutive lanes
// (lane & 3 the group position): the four lanes' eight E4M3 codes (two words) and, for lane & 3 ==
// 0, the scale code.
__device__ __forceinline__ void quantize8(float const (&v)[8], uint32_t &lo, uint32_t &hi,
                                          uint8_t &scale) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  float inv;
  scale = uint8_t(e8m0_from_amax(amax, &inv));
  lo = to_e4m3x2(v[0] * inv, v[1] * inv) | (to_e4m3x2(v[2] * inv, v[3] * inv) << 16);
  hi = to_e4m3x2(v[4] * inv, v[5] * inv) | (to_e4m3x2(v[6] * inv, v[7] * inv) << 16);
}

// ----- packed FP32 pairs (Blackwell .f32x2): each element rounded exactly as the scalar
// instruction -----
__device__ __forceinline__ uint64_t pk2(float lo, float hi) {
  uint64_t r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float2 upk2(uint64_t v) {
  float2 r;
  asm("mov.b64 {%0, %1}, %2;" : "=f"(r.x), "=f"(r.y) : "l"(v));
  return r;
}
__device__ __forceinline__ uint64_t fma2(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t d;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}
__device__ __forceinline__ uint64_t add2(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}
__device__ __forceinline__ uint64_t mul2(uint64_t a, uint64_t b) {
  uint64_t d;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b));
  return d;
}

// ----- ldmatrix / mma.sync -----
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t const (&a)[4], uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
               "{%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, void const *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
// 16 bytes, or 16 zero bytes when `valid` is false (nothing is read then)
__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, void const *src, bool valid,
                                                 uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst),
               "l"(src), "r"(valid ? 16 : 0), "l"(policy)
               : "memory");
}
// one arrival on the mbarrier once every prior cp.async of the thread landed (the count includes
// it)
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t barrier) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(barrier) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
// every committed group but the latest one landed
__device__ __forceinline__ void cp_async_wait_prior() {
  asm volatile("cp.async.wait_group 1;" ::: "memory");
}
} // namespace DRAFT_NS::kernels
