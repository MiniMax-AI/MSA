// Synchronisation primitives: monotonic counters, epoch stamps,
// 16 B system-scope records, mbarrier + bulk-copy helpers.
#pragma once
#include "m3_abi.h"

namespace m3 {

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---- scoped loads / stores / fences ------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_gpu(uint32_t *a, uint32_t v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_release_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t atom_add_release_gpu(uint32_t *a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(a), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void red_relaxed_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

// Entry-epoch handoff. The per-CTA epoch counter line is cold in HBM on every call; performing its
// RMW before the entry barrier would serialize every warp's first page copy behind that round trip.
// The service thread (producer warp 9 lane 0) instead only issues the counter load at kernel entry,
// completes the increment and store after the entry barrier, and then atomically publishes the
// CTA-local epoch word. Every role polls it at its first epoch use (counter wait targets / record
// epochs), which on every path sits behind a longer real dependency. The arena counters start at 0
// and the service thread publishes ++counter, so every published epoch is >= 1 and
// kEpochUnpublished (0) is the not-yet-published sentinel every reader spins on in epoch_get.
constexpr uint32_t kEpochUnpublished = 0u;
static_assert(
    kEpochUnpublished == 0u,
    "the zeroed arena counters publish their first epoch as 1, so 0 is never a published epoch");
__device__ __forceinline__ void epoch_publish(uint32_t *w, uint32_t e) { atomicExch(w, e); }
// Readers poll the CTA-local word with a relaxed CTA-scope shared load: a single-copy-atomic 32-bit
// read of the value the service thread's atomicExch published. The word covers no other data; its
// only writers are tid 0's sentinel store before the entry __syncthreads and the service thread's
// one atomicExch after it. The poll performs no read-modify-write, so the up to 256 threads of a
// role that read the epoch together do not serialize on one shared address.
__device__ __forceinline__ uint32_t epoch_get(const uint32_t *w) {
  uint32_t e;
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(w));
  do {
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];" : "=r"(e) : "r"(a) : "memory");
  } while (e == kEpochUnpublished);
  return e;
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// 16-byte records: a single scalar .b128 access is single-copy atomic, so payload and
// epoch are observed together (SASS STG/LDG.E.128.STRONG.SYS).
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
// Poll one record until its epoch word (w3) equals `epoch`; returns the payload words.
__device__ __forceinline__ void wait_rec(const void *a, uint32_t epoch, uint32_t &w0, uint32_t &w1,
                                         uint32_t &w2) {
  uint64_t lo, hi;
  ld_rec(a, lo, hi);
  while (uint32_t(hi >> 32) != epoch) {
    __nanosleep(32);
    ld_rec(a, lo, hi);
  }
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}

// ---- consumer named barrier (256 threads, id 1); producers never join
// ----------------------------
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}
__device__ __forceinline__ void producer_sync() {
  asm volatile("bar.sync 2, %0;" ::"n"(kProducerThreads) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// ---- monotonic arrival counter
// --------------------------------------------------------------------- Every epoch adds exactly
// `count` arrivals; the wait target for epoch e is count*e. Never reset.
struct Counter {
  uint32_t *word;
  __device__ __forceinline__ static Counter at(uint8_t *arena, int id) {
    return Counter{
        reinterpret_cast<uint32_t *>(arena + arena::kCounters + size_t(id) * arena::kCounterLine)};
  }
  // Consumer-group arrive: caller guarantees a consumer barrier already ordered this CTA's stores
  // (or pass presynced=false to add one). Only thread 0 issues the release RED.
  __device__ __forceinline__ void arrive(int tid, bool presynced) const {
    if (!presynced)
      consumer_sync();
    if (tid == 0)
      red_release_gpu_add(word, 1u);
  }
  __device__ __forceinline__ bool reached(uint32_t target) const {
    return static_cast<int32_t>(ld_relaxed_gpu(word) - target) >= 0;
  }
  // One polling thread, then an acquire fence; the caller propagates with a barrier.
  __device__ __forceinline__ void spin(uint32_t target) const {
    while (!reached(target))
      __nanosleep(32);
    fence_acquire_gpu();
  }
  // Consumer-group wait: tid 0 polls, acquire fence, consumer barrier.
  __device__ __forceinline__ void wait(int tid, uint32_t target) const {
    if (tid == 0)
      spin(target);
    consumer_sync();
  }
};

// ---- epoch stamp: writer publishes the current epoch, reader waits for equality ----------------
struct Stamp {
  uint32_t *word;
  __device__ __forceinline__ static Stamp at(uint8_t *arena, int idx) {
    return Stamp{reinterpret_cast<uint32_t *>(arena + arena::kStamps) + idx};
  }
  __device__ __forceinline__ void publish(uint32_t epoch) const { st_release_gpu(word, epoch); }
  __device__ __forceinline__ bool ready(uint32_t epoch) const {
    return ld_relaxed_gpu(word) == epoch;
  }
};

// ---- mbarrier / bulk copy
// ------------------------------------------------------------------------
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
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], "
               "%2;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_count(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst_smem, const void *src, uint32_t bytes,
                                         uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst_smem),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst_smem, const void *src, uint32_t bytes,
                                              uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::"r"(dst_smem),
               "l"(src), "r"(bytes), "r"(bar), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void bulk_s2g(void *dst, uint32_t src_smem, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst),
               "r"(src_smem), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bulk_s2g_wait() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
__device__ __forceinline__ void prefetch_l2_bulk(const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// 16-byte cp.async (LDGSTS) for small generic-proxy staging.
__device__ __forceinline__ void cp_async_16(uint32_t dst_smem, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst_smem), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// ---- shared-memory loads by 32-bit shared address -----------------------------------------------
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
__device__ __forceinline__ uint32_t lds_u8(uint32_t a) {
  uint16_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ float lds_f32(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint4 lds_128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}
// Transpose 32 rows x 16 bytes into the two adjacent m16n8k32 B fragments.
// For each 16-column panel, {x,z} is the low n8 fragment and {y,w} the high n8 fragment.
__device__ __forceinline__ uint4 ldsm_32x16_trans_b8(uint32_t a) {
  uint4 v;
  asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds_64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void sts_u8(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u8 [%0], %1;" ::"r"(a), "h"(uint16_t(v)) : "memory");
}
__device__ __forceinline__ void sts_128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}

// ---- warp helpers
// -------------------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ float halfwarp_sum(float v, unsigned mask) {
#pragma unroll
  for (int o = 8; o; o >>= 1)
    v += __shfl_xor_sync(mask, v, o, 16);
  return v;
}

} // namespace m3
