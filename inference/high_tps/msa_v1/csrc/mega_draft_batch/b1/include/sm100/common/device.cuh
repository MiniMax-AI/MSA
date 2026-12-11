#pragma once
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"
#include <cuda_bf16.h>
#include <utility>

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
// LL words: 64-bit elements {data (low 32 bits), tag (high 32 bits)}, written and read as .b64 /
// .v2.b64 accesses so every (data, tag) pair is one single-copy-atomic element: a word that carries
// the expected tag carries its data. The uint4 view of a 16-byte pair of words is {data 0, tag 0,
// data 1, tag 1}.
__device__ __forceinline__ uint64_t ll_word(uint32_t data, uint32_t tag) {
  return (uint64_t(tag) << 32) | data;
}
__device__ __forceinline__ void store_ll(void *p, uint32_t lo, uint32_t hi, uint32_t tag) {
  asm volatile("st.volatile.global.v2.b64 [%0],{%1,%2};" ::"l"(p), "l"(ll_word(lo, tag)),
               "l"(ll_word(hi, tag))
               : "memory");
}
__device__ __forceinline__ void store_ll2(void *p, uint32_t value, uint32_t tag) {
  asm volatile("st.volatile.global.b64 [%0],%1;" ::"l"(p), "l"(ll_word(value, tag)) : "memory");
}
__device__ __forceinline__ uint4 load_ll(void const *p) {
  uint64_t a, b;
  asm volatile("ld.volatile.global.v2.b64 {%0,%1},[%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
  return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}
// Self-validating 32-bit words (0: not written in this call) as 64-bit elements of two words: four
// words (two elements) or two words (one element).
__device__ __forceinline__ void store_sv4(void *p, uint4 v) {
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0],{%1,%2};" ::"l"(p),
               "l"((uint64_t(v.y) << 32) | v.x), "l"((uint64_t(v.w) << 32) | v.z)
               : "memory");
}
__device__ __forceinline__ void store_sv2(void *p, uint2 v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(p), "l"((uint64_t(v.y) << 32) | v.x)
               : "memory");
}
__device__ __forceinline__ uint4 load_sv4(void const *p) {
  uint64_t a, b;
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1},[%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
  return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}
__device__ __forceinline__ uint2 load_sv2(void const *p) {
  uint64_t a;
  asm volatile("ld.relaxed.gpu.global.b64 %0,[%1];" : "=l"(a) : "l"(p) : "memory");
  return make_uint2(uint32_t(a), uint32_t(a >> 32));
}
// GPU-scope LL accesses: the words a CTA of this GPU writes for CTAs of this GPU (partials,
// activations, q, block K / V); the cross-rank words (embedding rows, TP4 inboxes) keep the
// system-scope accesses above.
__device__ __forceinline__ void store_ll2_gpu(void *p, uint32_t value, uint32_t tag) {
  asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(p), "l"(ll_word(value, tag)) : "memory");
}
// `load_ll` of base + kOffset (an immediate offset: a poll keeps one base register live, not one
// per vector); kGpu: a GPU-scope LL word.
template <int64_t kOffset, bool kGpu = false>
__device__ __forceinline__ uint4 load_ll_at(uint8_t const *base) {
  static_assert(kOffset >= 0 && kOffset < (int64_t(1) << 31));
  uint64_t a, b;
  if (kGpu)
    asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1},[%2+%3];"
                 : "=l"(a), "=l"(b)
                 : "l"(base), "n"(kOffset)
                 : "memory");
  else
    asm volatile("ld.volatile.global.v2.b64 {%0,%1},[%2+%3];"
                 : "=l"(a), "=l"(b)
                 : "l"(base), "n"(kOffset)
                 : "memory");
  return make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}
template <class Offset, bool kGpu = false, int... K>
__device__ __forceinline__ void load_ll_all(uint4 *w, uint8_t const *base,
                                            std::integer_sequence<int, K...>) {
  ((w[K] = load_ll_at<Offset::at(K), kGpu>(base)), ...);
}
// `load_ll_at` predicated on `load` (otherwise w keeps its value).
template <int64_t kOffset, bool kGpu = false>
__device__ __forceinline__ void load_ll_at_if(uint4 &w, uint8_t const *base, bool load) {
  static_assert(kOffset >= 0 && kOffset < (int64_t(1) << 31));
  uint64_t a = (uint64_t(w.y) << 32) | w.x, b = (uint64_t(w.w) << 32) | w.z;
  if (kGpu)
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %3, 0; @p ld.relaxed.gpu.global.v2.b64 {%0,%1},[%2+%4]; }"
        : "+l"(a), "+l"(b)
        : "l"(base), "r"(int(load)), "n"(kOffset)
        : "memory");
  else
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %3, 0; @p ld.volatile.global.v2.b64 {%0,%1},[%2+%4]; }"
        : "+l"(a), "+l"(b)
        : "l"(base), "r"(int(load)), "n"(kOffset)
        : "memory");
  w = make_uint4(uint32_t(a), uint32_t(a >> 32), uint32_t(b), uint32_t(b >> 32));
}
template <class Offset, bool kGpu = false, int... K>
__device__ __forceinline__ void load_ll_pending(uint4 *w, uint8_t const *base, uint32_t pending,
                                                std::integer_sequence<int, K...>) {
  (load_ll_at_if<Offset::at(K), kGpu>(w[K], base, (pending >> K) & 1u), ...);
}
// Clears the bits of `pending` whose vector w[k] carries `tag` in both words.
template <int kN>
__device__ __forceinline__ uint32_t still_pending(uint4 const *w, uint32_t pending, uint32_t tag) {
#pragma unroll
  for (int k = 0; k < kN; ++k)
    if (w[k].y == tag && w[k].w == tag)
      pending &= ~(1u << k);
  return pending;
}
// Polls kN 16-byte LL vectors w[k] = base + Offset::at(k) (two words each) until each carries
// `tag`: every round has its loads in flight together (with backoff, the later rounds of a poll
// whose data lands piecewise move only what is missing). kBackoff: nanoseconds of sleep after a
// round in which none of the thread's pending vectors arrived (polls that start long before their
// data, e.g. the norms' cross-rank inboxes, then do not flood L2 while the other CTAs' hand-offs
// run). Polls without backoff (data expected within a few round trips: the GEMM partials) reload
// every vector each round without predicates: per-vector predicates let ptxas place each vector's
// tag check between the loads, and every load would then wait for the previous one's round trip.
template <int kN, class Offset, int kBackoff = 0, bool kGpu = false>
__device__ __forceinline__ void poll_ll(uint4 *w, uint8_t const *base, uint32_t tag) {
  static_assert(kN <= 32);
  uint32_t const all = kN == 32 ? ~0u : (1u << kN) - 1u;
  if (kBackoff == 0) {
    do
      load_ll_all<Offset, kGpu>(w, base, std::make_integer_sequence<int, kN>{});
    while (still_pending<kN>(w, all, tag) != 0);
    return;
  }
  uint32_t pending = all;
#pragma unroll
  for (int k = 0; k < kN; ++k)
    w[k] = make_uint4(0, 0, 0, 0);
  while (pending != 0) {
    load_ll_pending<Offset, kGpu>(w, base, pending, std::make_integer_sequence<int, kN>{});
    uint32_t const left = still_pending<kN>(w, pending, tag);
    if (left == pending)
      __nanosleep(kBackoff);
    pending = left;
  }
}
__device__ __forceinline__ void wait_gpu(uint32_t const *p, uint32_t target) {
  while (int32_t(load_acquire_gpu(p) - target) < 0)
    __nanosleep(32);
}
__device__ __forceinline__ void wait_sys(uint32_t const *p, uint32_t target) {
  while (int32_t(load_acquire_sys(p) - target) < 0)
    __nanosleep(32);
}

// ----- CTA barriers -----
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
__device__ __forceinline__ void producer_sync() { asm volatile("bar.sync 2,128;" ::: "memory"); }
__device__ __forceinline__ void epilogue_sync() { asm volatile("bar.sync 3,128;" ::: "memory"); }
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
// One bounded wait (a suspend-time hint of about `hint` ns) for the phase; true once it completed.
__device__ __forceinline__ bool try_bar(uint32_t p, uint32_t phase, uint32_t hint) {
  uint32_t done;
  asm volatile("{ .reg .pred d; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 d,[%1],%2,%3; "
               "selp.u32 %0,1,0,d; }"
               : "=r"(done)
               : "r"(p), "r"(phase), "r"(hint)
               : "memory");
  return done != 0;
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
// L2 prefetch of a 5D tensor-map box (no shared memory, no barrier).
__device__ __forceinline__ void tma_prefetch_5d(CUtensorMap const *map, int c0, int c1, int c2,
                                                int c3, int c4) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
               : "memory");
}
// L2 prefetch of a 3D tensor-map box.
__device__ __forceinline__ void tma_prefetch_3d(CUtensorMap const *map, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0,{%1,%2,%3}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}
// L2 prefetch of the line holding `p`.
__device__ __forceinline__ void prefetch_l2(void const *p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void tma_load_5d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            int c2, int c3, int c4, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier),
               "l"(evict_first_policy())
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
// A contiguous global range into shared memory (bulk copy), completing on `barrier`'s transaction
// count.
__device__ __forceinline__ void bulk_load(void *dst, void const *src, uint32_t bytes,
                                          uint32_t barrier) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(
          smem_address(dst)),
      "l"(src), "r"(bytes), "r"(barrier)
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
// MN-major BF16 rows with 128-byte swizzle (V as the B operand of P V): 64-element MN atoms (one
// 128-byte row of a page) `atom` bytes apart, 8-row K groups 1024 bytes apart.
__device__ __forceinline__ uint64_t mn_desc(void const *p, uint32_t atom) {
  return desc_encode(smem_address(p)) | (desc_encode(atom) << 16) | (desc_encode(8 * 128) << 32) |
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
// The same with A (M128 x K32 E4M3, four codes per 32-bit column, 8 columns) read from TMEM at
// `a_tmem`.
__device__ __forceinline__ void mma_mxf8_ts(uint32_t accumulator, uint32_t a_tmem, uint64_t b_desc,
                                            uint32_t sfa, uint32_t sfb, bool accumulate,
                                            uint32_t scale_byte, int n) {
  uint32_t const descriptor =
      (uint32_t(n >> 3) << 17) | (1u << 23) | (1u << 27) | (scale_byte << 29) | (scale_byte << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], [%1], %2, %3, [%4], [%5], p; }" ::"r"(accumulator),
               "r"(a_tmem), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}
// 128 rows x 32 bytes of a K-major smem operand (`descriptor`) into TMEM lanes 0-127, 8 columns at
// `destination`.
__device__ __forceinline__ void copy_rows32(uint32_t destination, uint64_t descriptor) {
  asm volatile("tcgen05.cp.cta_group::1.128x256b [%0], %1;" ::"r"(destination), "l"(descriptor)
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
__device__ __forceinline__ void load_acc32(uint32_t address, float (&v)[32]) {
  uint32_t r[32];
  // the wait shares the asm statement: the outputs are defined only once the load retired
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]),
                 "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
                 "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
                 "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]),
                 "=r"(r[31])
               : "r"(address)
               : "memory");
#pragma unroll
  for (int i = 0; i < 32; ++i)
    v[i] = __uint_as_float(r[i]);
}
// 64 consecutive accumulator columns of the warp's 32 lanes (one load, waited in the same
// statement).
__device__ __forceinline__ void load_acc64(uint32_t address, float (&v)[64]) {
  uint32_t r[64];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,"
               "%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%"
               "38,%39,%40,%41,%42,"
               "%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%"
               "63}, [%64];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]),
                 "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
                 "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
                 "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]),
                 "=r"(r[31]), "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]),
                 "=r"(r[37]), "=r"(r[38]), "=r"(r[39]), "=r"(r[40]), "=r"(r[41]), "=r"(r[42]),
                 "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]), "=r"(r[48]),
                 "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]),
                 "=r"(r[55]), "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]),
                 "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
               : "r"(address)
               : "memory");
#pragma unroll
  for (int i = 0; i < 64; ++i)
    v[i] = __uint_as_float(r[i]);
}
// The same `x`-column load of `chains` accumulators `stride` columns apart (all loads in flight,
// one wait).
__device__ __forceinline__ void load_acc16x4(uint32_t address, uint32_t stride, float (&v)[4][16]) {
  uint32_t r[64];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%64];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%65];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, [%66];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
               "{%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%67];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]),
                 "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
                 "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
                 "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]),
                 "=r"(r[31]), "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]),
                 "=r"(r[37]), "=r"(r[38]), "=r"(r[39]), "=r"(r[40]), "=r"(r[41]), "=r"(r[42]),
                 "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]), "=r"(r[48]),
                 "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]),
                 "=r"(r[55]), "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]),
                 "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
               : "r"(address + 0 * stride), "r"(address + 1 * stride), "r"(address + 2 * stride),
                 "r"(address + 3 * stride)
               : "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 16; ++i)
      v[j][i] = __uint_as_float(r[16 * j + i]);
}
__device__ __forceinline__ void load_acc8x4(uint32_t address, uint32_t stride, float (&v)[4][8]) {
  uint32_t r[32];
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%32];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%8,%9,%10,%11,%12,%13,%14,%15}, [%33];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%16,%17,%18,%19,%20,%21,%22,%23}, [%34];\n\t"
               "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%24,%25,%26,%27,%28,%29,%30,%31}, [%35];\n\t"
               "tcgen05.wait::ld.sync.aligned;"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]),
                 "=r"(r[7]), "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]),
                 "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), "=r"(r[16]), "=r"(r[17]), "=r"(r[18]),
                 "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), "=r"(r[24]),
                 "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]),
                 "=r"(r[31])
               : "r"(address + 0 * stride), "r"(address + 1 * stride), "r"(address + 2 * stride),
                 "r"(address + 3 * stride)
               : "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[j][i] = __uint_as_float(r[8 * j + i]);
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
// Two FP32 values in one 64-bit register pair (x low) and the packed FP32x2 operations of sm_100:
// each is two IEEE round-to-nearest operations in one instruction, bitwise identical to the scalar
// ones.
__device__ __forceinline__ uint64_t f2(float lo, float hi) {
  uint64_t r;
  asm("mov.b64 %0, {%1,%2};" : "=l"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float2 f2v(uint64_t v) {
  float2 r;
  asm("mov.b64 {%0,%1}, %2;" : "=f"(r.x), "=f"(r.y) : "l"(v));
  return r;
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
// A BF16 pair word (lo in bits 0-15) as two FP32 values.
__device__ __forceinline__ uint64_t bf2f2(uint32_t w) {
  return f2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}
// An FP32 pair rounded to BF16 (RNE) and back.
__device__ __forceinline__ uint64_t bf16r2(uint64_t v) {
  float2 const f = f2v(v);
  return bf2f2(pack_bf16(f.x, f.y));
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
// Read-once streams (KV window rows, weight scale rows, embedding rows) carry an L2 evict_first
// policy so they do not displace the polled exchange buffers of the call from L2.
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, void const *src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src),
               "l"(policy)
               : "memory");
}
__device__ __forceinline__ uint32_t ldg_ef(uint32_t const *p, uint64_t policy) {
  uint32_t v;
  asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(policy));
  return v;
}
__device__ __forceinline__ uint2 ldg_ef(uint2 const *p, uint64_t policy) {
  uint2 v;
  asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(policy));
  return v;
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
