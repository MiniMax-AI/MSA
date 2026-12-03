#pragma once
// PTX wrappers of the attention kernel: ordered global loads, stores and reductions, the 16-B
// records, named barriers, the counter lines, mbarriers, bulk and cp.async copies, shared memory
// accesses and warp reductions.
#include "ia_m3_abi.h"

namespace m3ia {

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
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed_gpu_add(uint32_t *a, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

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

__device__ __forceinline__ void st_rec_gpu(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                           uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.gpu.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void ld_rec_gpu(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}

// The tag of a record or flag that this kernel writes into a slot region whose bytes other formats
// also write: the kPvIn slots (other instances' segment records; ia_tp7m_item.cuh seg_chunk_rec)
// and the OPROJ pair scratch MegaArgs::panel_partial (their FP32 partials and records;
// ia_tp7m_oproj.cuh pair_flag_tag). The call's slot epoch e as a word that is a NaN both as an FP32
// value and as the upper bf16 of a bf16 pair (exponent bits 30..23 all ones, mantissa bit 22 set)
// for EVERY epoch, so no finite FP32 or bf16-pair payload of those formats can ever equal it (the
// complement ~e has that property only while e < 2^23): bits 21..0 carry e's bits 21..0 and the
// sign bit e's bit 22, so the tag is injective over any 2^23 consecutive epochs (only a record of
// this format written exactly k 2^23 calls of the slot earlier and never rewritten since could
// carry the current tag). The ABI's own record formats (selection, Q8 / K8, RS / AG inbox records)
// keep their full-epoch tags: every instance writes those regions in the ABI's format.
__host__ __device__ constexpr uint32_t nonfinite_tag(uint32_t e) {
  return 0x7FC00000u | (e & 0x003FFFFFu) | ((e & 0x00400000u) << 9);
}
static_assert(nonfinite_tag(0u) == 0x7FC00000u && nonfinite_tag(0x00400000u) == 0xFFC00000u &&
                  nonfinite_tag(0x0040ABCDu) == 0xFFC0ABCDu &&
                  nonfinite_tag(0x00800001u) == 0x7FC00001u &&
                  (nonfinite_tag(0xFFFFFFFFu) & 0x7FC00000u) == 0x7FC00000u,
              "a NaN as FP32 and as the upper bf16 of a pair for every epoch");

__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}
__device__ __forceinline__ void producer_sync() {
  asm volatile("bar.sync 2, %0;" ::"n"(kProducerThreads) : "memory");
}
// a named barrier's non-blocking arrival (bar.arrive: marks the thread's arrival; the threads that
// bar.sync the same barrier with the same count wait for it; ordering of the arriving thread's
// earlier memory accesses as bar.sync's)
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// Named barriers of the layer kernel: 0 the CTA (__syncthreads, named_sync(0, kBlock)), 1 the
// consumer warps, 2 the producer warps, 3 / 4 / 5 the item's WG0 / WG1 / producer group
// (ia_tp7m_item.cuh), 6 / 7 the split PROJ -> QKFIN boundary (ia_tp7m_body.cuh). At G <= 2 an item
// CTA's consumer warps hand their main-head Q^T rows to the issuer by their own q_full arrivals
// (ia_tp7m_item_phase.cuh phase_item_qfull_arrive), with no named barrier.

// Counter line id of the arena's counter set of request count b (arena::counter_set_off): every
// call uses the set of its own B (the request table's).
struct Counter {
  uint32_t *word;
  __device__ __forceinline__ static Counter at(uint8_t *arena, int b, int id) {
    return Counter{reinterpret_cast<uint32_t *>(arena + arena::counter_set_off(b) +
                                                size_t(id) * arena::kCounterLine)};
  }
};

// X-ready (kCntXqAttnReady and its kCntReps - 1 replica lines, x_ready_line): one release arrival
// of `add` on every replica line of the counter set of request count b; a reader polls the replica
// sel & (kCntReps - 1) (rep_counter), so the pollers spread over the four lines.
static_assert(x_ready_line(kCntReps - 1) < kCntPvIn,
              "the X-ready replicas precede the split-merge lines");
__device__ __forceinline__ void rep_arrive(uint8_t *arena, int b, int tid, uint32_t add = 1u) {
  if (tid == 0) {
    // release only (the arrival publishes; thread 0 acquires nothing here): fence.release.gpu,
    // then the relaxed reds, the PTX release pattern; the same MEMBAR.GPU without fence.acq_rel's
    // L1 invalidation
    asm volatile("fence.release.gpu;" ::: "memory");
#pragma unroll
    for (int r = 0; r < kCntReps; ++r)
      red_relaxed_gpu_add(Counter::at(arena, b, x_ready_line(r)).word, add);
  }
}
__device__ __forceinline__ Counter rep_counter(uint8_t *arena, int b, int sel) {
  return Counter::at(arena, b, x_ready_line(sel & (kCntReps - 1)));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// try_wait with a suspend-time hint of 10 ms: a thread whose phase is incomplete stays suspended
// until the phase completes (which resumes it) instead of retrying at the system-dependent default
// limit, so a waiting warp takes fewer issue slots from the warps of its sub-partition. The same
// acquire and the same completion condition.
// Used by the ITEM roles (ia_tp7m_item.cuh); the unit engine, OPROJ and NORM wait with
// mbar_wait_spin (below).
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, "
               "[%0], %1, 10000000;\n\t"
               "@P1 bra DONE_%=;\n\tbra WAIT_%=;\n\tDONE_%=:\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
// the same wait without the suspend-time hint (try_wait's own system-dependent time limit, then a
// re-poll): the unit engine's (PROJ / OPROJ) waits, whose page chain is latency-bound, and the NORM
// rows' wait; the ITEM roles use mbar_wait's hint (their sub-partitions are issue-bound)
__device__ __forceinline__ void mbar_wait_spin(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, "
               "[%0], %1;\n\t"
               "@P1 bra DONE_%=;\n\tbra WAIT_%=;\n\tDONE_%=:\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
__device__ __forceinline__ void mbar_inval(uint32_t bar) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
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
__device__ __forceinline__ void prefetch_l2_bulk(const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

// The whole converged warp: the lane elect.sync elects from the full mask arms bar with `bytes` of
// transaction (one arrival, as mbar_arrive_expect_tx) and issues the bulk copy that completes them
// (as bulk_g2s_hint): one thread's two instructions without the compiler's per-instruction elect /
// broadcast loop of a divergent single-lane branch.
__device__ __forceinline__ void expect_bulk_hint_elect(uint32_t bar, uint32_t dst_smem,
                                                       const void *src, uint32_t bytes,
                                                       uint64_t policy) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;\n\t"
      "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%1], "
      "[%2], %3, "
      "[%0], %4;\n\t}" ::"r"(bar),
      "r"(dst_smem), "l"(src), "r"(bytes), "l"(policy)
      : "memory");
}
// The whole converged warp, one elected lane: a B stage's three copies, the scale rows on sfull, K
// block 0 on full, K block 1 on full1 (each its arrive.expect_tx of its bytes, issued in that order
// by the one elected lane), so that the MMAs of a page's first K block need only the stage's first
// half.
__device__ __forceinline__ void bstage_elect3(uint32_t sfull, uint32_t full, uint32_t full1,
                                              uint32_t sf_dst, const void *sf_src,
                                              uint32_t sf_bytes, uint32_t c0_dst,
                                              const void *c0_src, uint32_t c1_dst,
                                              const void *c1_src, uint32_t c_bytes) {
  asm volatile("{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %5;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%3], [%4], "
               "%5, [%0];\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %10;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%6], [%7], "
               "%10, [%1];\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%2], %10;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%8], [%9], "
               "%10, [%2];\n\t}" ::"r"(sfull),
               "r"(full), "r"(full1), "r"(sf_dst), "l"(sf_src), "r"(sf_bytes), "r"(c0_dst),
               "l"(c0_src), "r"(c1_dst), "l"(c1_src), "r"(c_bytes)
               : "memory");
}
// bstage_elect3 in two parts, for the in-pass B refill of the unit engine (produce_pass): _lo the
// scale rows on sfull and K block 0 on full, _hi K block 1 on full1 (each its arrive.expect_tx of
// its bytes, then its copy, by the one elected lane of the converged warp): the same copies, bytes
// and barriers as bstage_elect3.
__device__ __forceinline__ void bstage_elect_lo(uint32_t sfull, uint32_t full, uint32_t sf_dst,
                                                const void *sf_src, uint32_t sf_bytes,
                                                uint32_t c0_dst, const void *c0_src,
                                                uint32_t c_bytes) {
  asm volatile("{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %4;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%2], [%3], "
               "%4, [%0];\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], %7;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%5], [%6], "
               "%7, [%1];\n\t}" ::"r"(sfull),
               "r"(full), "r"(sf_dst), "l"(sf_src), "r"(sf_bytes), "r"(c0_dst), "l"(c0_src),
               "r"(c_bytes)
               : "memory");
}
__device__ __forceinline__ void bstage_elect_hi(uint32_t full1, uint32_t c1_dst, const void *c1_src,
                                                uint32_t c_bytes) {
  asm volatile("{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
               "@e mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %3;\n\t"
               "@e cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%1], [%2], "
               "%3, [%0];\n\t}" ::"r"(full1),
               "r"(c1_dst), "l"(c1_src), "r"(c_bytes)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint32_t lds_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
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

__device__ __forceinline__ uint2 lds_64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void sts_128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void sts_64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(a), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ float warp_max(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}

} // namespace m3ia
