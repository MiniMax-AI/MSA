/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Synchronization primitives: monotonic u64 counters (target = count * epoch), 16-byte
// epoch records, mbarriers, bulk and tensor copies, proxy fences and the diagnostic wait
// deadline. Adapted from the msa_v2 high_tps indexer-attention m3_sync.cuh.
#pragma once

#include <cstdio>

#include "config.cuh"

namespace attention_b9_12::ATTENTION_NS {

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ---- programmatic dependent launch (the non-mega stage kernels) ------------------
// griddepcontrol.wait: the executing thread waits until the preceding stage kernel of the stream (and with it, since
// every CTA of every stage executes this wait before it exits, every earlier stage of the call) has completed and its
// memory operations are visible. Every read of a predecessor's output follows it in the reading thread.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// griddepcontrol.launch_dependents: this CTA lets the next stage kernel launch (once every CTA has executed it or
// exited); the next stage still waits for this one's completion before it reads any of its outputs.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ---- deadline (diagnostic binary only) ------------------------------------------
__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

template <bool kDiag> struct Deadline {
  unsigned long long end;
  __device__ __forceinline__ void start(const Params &p) {
    if constexpr (kDiag) {
      end = p.wait_timeout_ns ? globaltimer() + p.wait_timeout_ns : 0ull;
    }
  }
  // Report (cta, thread, site, observed, target), then trap; the context is lost after the
  // trap, so the report goes to the device printf buffer.
  __device__ __forceinline__ void check(const Params &p, uint32_t site, uint64_t observed,
                                        uint64_t target) const {
    if constexpr (kDiag) {
      if (end != 0ull && globaltimer() > end) {
        printf("attention wait timeout: rank %d cta %d thread %d site 0x%x observed %llu "
               "target %llu\n",
               p.tp_rank, int(blockIdx.x), int(threadIdx.x), site,
               (unsigned long long)observed, (unsigned long long)target);
        asm volatile("trap;");
      }
    }
  }
};

// ---- scoped global accesses ---------------------------------------------------
__device__ __forceinline__ uint64_t ld_relaxed_u64(const uint64_t *a) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t ld_acquire_u64(const uint64_t *a) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_u32(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void red_relaxed_add(uint64_t *a, uint64_t v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ void red_release_add(uint64_t *a, uint64_t v) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t atom_acq_rel_add(uint64_t *a, uint64_t v) {
  uint64_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(a), "l"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ void fence_acquire_gpu() { asm volatile("fence.acquire.gpu;" ::: "memory"); }
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
// Release of several counters with one fence: "fence.acq_rel; red.relaxed [M]" is a release pattern
// on every M (PTX memory model, release patterns, form 3). red.release lowers to MEMBAR.GPU + RED, so
// k back-to-back red.release cost k serialized round trips; this costs one.
__device__ __forceinline__ void release_counters(uint64_t *const *words, int count) {
  fence_acq_rel_gpu();
  for (int i = 0; i < count; ++i) red_relaxed_add(words[i], 1ull);
}
// Order this thread's generic global writes before later async-proxy (TMA / bulk) reads.
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// Read-only loads the compiler may not sink below a later poll loop (asm volatile keeps the issue
// point): prefetches of inputs whose latency should overlap a cross-CTA wait.
__device__ __forceinline__ uint32_t ldg_nc_u32(const void *a) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(a));
  return v;
}
__device__ __forceinline__ uint4 ldg_nc_128(const void *a) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ uint4 ld_cg_128(const void *a) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
// Drops a 128-byte line from L2 without writing it back: semantically a weak write of an indeterminate value. Used only
// for lines that exactly one reader consumes per call, that are never polled, and that the kernel completely rewrites
// before releasing them to their reader in every later call (the PROJ K-split partials, see proj::qkfin_records).
__device__ __forceinline__ void discard_l2_line(const void *a) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(a) : "memory");
}
__device__ __forceinline__ uint2 ld_cg_64(const void *a) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float ld_cg_f32(const float *a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(a) : "memory");
  return v;
}
// 16-byte records: a scalar .b128 access is single-copy atomic, so the payload and its tag are
// observed together (a .v4.u32 access is four accesses and may tear).
__device__ __forceinline__ void st_rec(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                       uint32_t tag) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(tag) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.gpu.global.b128 [%0], r;\n\t}"
               ::"l"(a), "l"(lo), "l"(hi)
               : "memory");
}
// 8-byte records {32-bit payload, 32-bit tag}: one single-copy-atomic .b64 store.
__device__ __forceinline__ void st_rec64(void *a, uint32_t payload, uint32_t tag) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(a), "l"(uint64_t(payload) | (uint64_t(tag) << 32))
               : "memory");
}
// Two consecutive 8-byte records in one 16-byte store (each record is still read on its own).
__device__ __forceinline__ void st_rec64x2(void *a, uint32_t p0, uint32_t p1, uint32_t tag) {
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" ::"l"(a), "l"(uint64_t(p0) | (uint64_t(tag) << 32)),
               "l"(uint64_t(p1) | (uint64_t(tag) << 32))
               : "memory");
}
// A 4-byte record (the non-mega score records: one FP32 score, untagged; read once after the producing stage completed).
__device__ __forceinline__ void st_rec32(void *a, uint32_t payload) {
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(a), "r"(payload) : "memory");
}
__device__ __forceinline__ uint32_t ld_rec32(const void *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 ld_rec64(const void *a) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return make_uint2(uint32_t(v), uint32_t(v >> 32));
}
__device__ __forceinline__ uint4 ld_rec(const void *a) {
  uint64_t lo, hi;
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a)
               : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}

// ---- asynchronous global -> shared copies (no registers held while in flight) ----
__device__ __forceinline__ void cp_async_4(uint32_t dst, const void *src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_16_hint(uint32_t dst, const void *src, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(policy) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// ---- clusters of two CTAs (the OPROJ K-split pairs exchange their halves through distributed shared memory) ----
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait;" ::: "memory"); }
// Arrival on the cluster barrier's current phase, releasing this thread's prior memory operations at cluster scope.
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
// The shared address of `local` in cluster CTA `rank`.
__device__ __forceinline__ uint32_t cluster_map(uint32_t local, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_f32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void st_cluster_v4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
// A 16-byte store into another CTA of the cluster that completes 16 bytes of the transaction count of that CTA's
// mbarrier `remote_bar` (an asynchronous store: no fence, the barrier's phase completion makes it visible to its waiters).
__device__ __forceinline__ void st_async_cluster_v4(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                                                    uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(remote_bar)
               : "memory");
}
// Arrive on an mbarrier of another CTA of the cluster, releasing this thread's prior writes at cluster scope.
__device__ __forceinline__ void mbar_arrive_remote(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
// Wait for a phase with acquire semantics at cluster scope (the arrivals came from the other CTA).
template <bool kDiag>
__device__ __forceinline__ void mbar_wait_cluster(const Params &p, const Deadline<kDiag> &d, uint32_t site,
                                                  uint32_t bar, uint32_t parity) {
  for (;;) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, P1;\n\t}"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity)
                 : "memory");
    if (ok) break;
    d.check(p, site, parity, bar);
  }
}

// A test of a phase with acquire semantics at cluster scope (the transactions came from the other CTA of the cluster).
__device__ __forceinline__ bool mbar_test_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}

// ---- named barriers (0: whole CTA; 1: consumers; 2: runtime TopK; 3: producers) ----
__device__ __forceinline__ uint32_t thread_index() {
  uint32_t t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}
// The whole CTA (barrier 0, every thread), joined from the producer and the consumer branches.
__device__ __forceinline__ void cta_sync() {
  asm volatile("bar.sync 0, %0;" ::"n"(kBlock) : "memory");
}
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}
// Release hand-off: the consumers arrive (no wait) and the release helper warp syncs, then
// publishes their prior writes with a cumulative release. Barriers 4 / 5, 256 + 32 threads.
constexpr int kBarReleaseFirst = 4;
constexpr int kBarReleaseLast = 5;
constexpr int kReleaseThreads = kConsumerThreads + 32;
__device__ __forceinline__ void release_arrive(bool last) {
  if (last)
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarReleaseLast), "n"(kReleaseThreads) : "memory");
  else
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarReleaseFirst), "n"(kReleaseThreads) : "memory");
}
__device__ __forceinline__ void release_sync(bool last) {
  if (last)
    asm volatile("bar.sync %0, %1;" ::"n"(kBarReleaseLast), "n"(kReleaseThreads) : "memory");
  else
    asm volatile("bar.sync %0, %1;" ::"n"(kBarReleaseFirst), "n"(kReleaseThreads) : "memory");
}
__device__ __forceinline__ void producer_sync() {
  asm volatile("bar.sync 3, %0;" ::"n"(kProducerThreads) : "memory");
}

// ---- monotonic counters ---------------------------------------------------------
struct Counter {
  uint64_t *word;
  __device__ __forceinline__ static Counter at(uint8_t *arena_base, int id) {
    return Counter{reinterpret_cast<uint64_t *>(arena_base + arena::kCounters +
                                                size_t(id) * arena::kLine)};
  }
  // Caller orders the CTA's prior writes with a barrier; one thread releases (the release
  // is cumulative over the writes the barrier ordered before it).
  __device__ __forceinline__ void arrive_one() const { red_release_add(word, 1ull); }
  template <bool kDiag>
  __device__ __forceinline__ void spin(const Params &p, const Deadline<kDiag> &d, uint32_t site,
                                       uint64_t target) const {
    uint64_t v = ld_relaxed_u64(word);
    while (v < target) {
      d.check(p, site, v, target);
      v = ld_relaxed_u64(word);  // no back-off: every hop is on the critical path
    }
    fence_acquire_gpu();
  }
};

// ---- mbarrier / bulk copy ---------------------------------------------------------
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
// A potentially suspending test of a phase: returns once the phase completed or about hint_ns elapsed (the
// thread does not take issue slots while suspended).
__device__ __forceinline__ bool mbar_try_hint(uint32_t bar, uint32_t parity, uint32_t hint_ns) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2, %3;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity), "r"(hint_ns)
               : "memory");
  return ok != 0;
}
// The SCORE issue threads' bounded wait while neither of their groups has a decoded page.
constexpr uint32_t kIssueWaitHintNs = 64;
// Non-blocking test of a phase.
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n\t"
               "selp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
template <bool kDiag>
__device__ __forceinline__ void mbar_wait(const Params &p, const Deadline<kDiag> &d, uint32_t site,
                                          uint32_t bar, uint32_t parity) {
  while (!mbar_try(bar, parity)) {
    d.check(p, site, parity, bar);
  }
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// count arrivals at once (a barrier whose arrivals are per warp, completed by one thread on a path without warps).
__device__ __forceinline__ void mbar_arrive_count(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ uint64_t l2_evict_last() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void *src, uint32_t bytes,
                                         uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap *map, int c0, int c1,
                                            uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap *map, int c0, int c1,
                                            int c2, uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
               ".L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(bar),
               "l"(policy)
               : "memory");
}
// One TMA box of a 3-D tensor into L2 (no shared-memory destination).
__device__ __forceinline__ void tma_prefetch_3d(const CUtensorMap *map, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" ::"l"(
                   reinterpret_cast<uint64_t>(map)),
               "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}
// The same box into L2 with an L2 cache-policy hint (e.g. evict_last for a weight hinted well ahead of its copies).
__device__ __forceinline__ void tma_prefetch_3d_hint(const CUtensorMap *map, int c0, int c1, int c2, uint64_t policy) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile.L2::cache_hint [%0, {%1, %2, %3}], %4;" ::"l"(
                   reinterpret_cast<uint64_t>(map)),
               "r"(c0), "r"(c1), "r"(c2), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void prefetch_l2_hint(const void *src, uint32_t bytes, uint64_t policy) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(src), "r"(bytes), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void prefetch_tensormap(const CUtensorMap *map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(map)) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// One line into L2 (a plain prefetch: no data into the SM, no ordering).
__device__ __forceinline__ void prefetch_line(const void *src) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(src));
}
// L2 warming of the per-call destinations that a release (or a poller) waits on: the layer's arena and cache lines
// were last touched one layer rotation ago (usually HBM-cold), and partial-line stores into a cold line (scale bytes,
// 16- and 8-byte records, NVFP4 cache rows) wait for the line's fill before the release fence that publishes them
// completes. Their lines are prefetched into L2 well ahead of the stores (no data moves into the SM).
constexpr bool kWarmL2 = true;
// TOPK rows of at most this many visible pages warm their score records' lines (the SCORE CTAs' 8-byte records and
// TOPK's first poll then hit L2).
// (B = 9, every row a pair row: every row's records, read once by the selection. B >= 10: rows of at most 1024 pages; the
// solo rows' later ATTN rounds stream their K / V pages while these prefetches would still be in flight.)
constexpr int kWarmScorePages = kSoloRows == 0 ? kMaxPages : 1024;

// ---- shared-memory access by address ---------------------------------------------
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
__device__ __forceinline__ void sts_128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void sts_u8(uint32_t a, uint32_t v) {
  asm volatile("st.shared.u8 [%0], %1;" ::"r"(a), "h"(uint16_t(v)) : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Optional per-OP timestamps (diagnostic binary), in the trace row of the mega CTA id `row` (stage kernels whose grid is a
// sub-range of the 148 CTAs pass it; -1 = blockIdx.x).
template <bool kDiag>
__device__ __forceinline__ void trace(const Params &p, int id, int tid, int row = -1) {
  if constexpr (kDiag) {
    if (p.trace != nullptr && tid == 0) p.trace[(row < 0 ? int(blockIdx.x) : row) * 32 + id] = globaltimer();
  }
}

// The same stamp from whichever thread calls it.
template <bool kDiag>
__device__ __forceinline__ void trace_here(const Params &p, int id) {
  if constexpr (kDiag) {
    if (p.trace != nullptr) p.trace[blockIdx.x * 32 + id] = globaltimer();
  }
}

// Diagnostic cycle counter (0 in the timed binary): segment sums reported through trace_add as cycles / 2.
template <bool kDiag>
__device__ __forceinline__ uint32_t dclk() {
  if constexpr (kDiag) return uint32_t(clock());
  else return 0u;
}

// Diagnostic segment clock (diag binary only): lap(k) adds the cycles since the previous lap to acc[k].
struct DiagLaps {
  uint32_t acc[6];
  uint32_t t0;
};
template <bool kDiag>
__device__ __forceinline__ void diag_lap(DiagLaps &d, int k) {
  if constexpr (kDiag) {
    const uint32_t t = uint32_t(clock());
    d.acc[k] += t - d.t0;
    d.t0 = t;
  }
}

// Diagnostic duration, stored as (this CTA's entry stamp + ns) so ring_trace reports it in us.
template <bool kDiag>
__device__ __forceinline__ void trace_add(const Params &p, int id, int tid, unsigned long long ns) {
  if constexpr (kDiag) {
    if (p.trace != nullptr && tid == 0) p.trace[blockIdx.x * 32 + id] = p.trace[blockIdx.x * 32] + ns;
  }
}

}  // namespace attention_b9_12::ATTENTION_NS
