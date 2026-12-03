#pragma once

// Waits with the deadline trap, shared-memory copies, mbarriers and TMA, the cross-CTA / cross-rank
// hand-over words and the per-call context passed to every OP.

#include "common/numeric.cuh"
#include "common/tcgen05.cuh"

namespace dspark_draft {
namespace {

__device__ __forceinline__ unsigned long long globaltimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// A wait longer than kWaitTimeoutNs (e.g. a rank that never issues the call) traps, so the launch
// fails with an error instead of hanging the device.
__device__ __forceinline__ void check_deadline(unsigned long long start) {
  if (globaltimer() - start > kWaitTimeoutNs)
    __trap();
}
__device__ __forceinline__ uint32_t smem_u32(void const *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, void const *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
// 16-byte copy with zero fill (src_bytes = 16 copies, 0 writes zeros; the source is still read as
// an address) and an L2 cache policy (the context K / V rows: streamed once per layer, they go
// first when L2 needs room).
__device__ __forceinline__ void cp_async_16_zfill_policy(uint32_t dst, void const *src,
                                                         uint32_t src_bytes, uint64_t policy) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst),
               "l"(src), "r"(src_bytes), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
// Wait until at most `pending` (0 .. 2) of this thread's committed groups are incomplete.
__device__ __forceinline__ void cp_async_wait_pending(int pending) {
  if (pending <= 0)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
  else if (pending == 1)
    asm volatile("cp.async.wait_group 1;" ::: "memory");
  else
    asm volatile("cp.async.wait_group 2;" ::: "memory");
}
__device__ __forceinline__ uint32_t lds_u32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void sts_u128(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 lds_u128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

// mbarriers and TMA.
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n "
               "selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
// The non-blocking test of a phase's completion.
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n "
               "selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0;
}
// The potentially blocking test with a suspend-time hint (ns): the thread sleeps at most about that
// long for the phase.
__device__ __forceinline__ bool mbar_try_wait_hint(uint32_t bar, uint32_t parity, uint32_t ns) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n "
               "selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok)
               : "r"(bar), "r"(parity), "r"(ns)
               : "memory");
  return ok != 0;
}
// The potentially blocking test (system-dependent suspend window), re-issued until the phase
// completes; the deadline is checked between the tests.
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  if (mbar_try_wait(bar, parity))
    return;
  unsigned long long const start = globaltimer();
  while (!mbar_try_wait(bar, parity))
    check_deadline(start);
}
// Weights are streamed once per call: they go first when L2 needs room, so the activations stay
// resident.
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  return policy;
}
__device__ __forceinline__ void bulk_load(uint32_t dst, void const *src, uint32_t bytes,
                                          uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1], %2, [%3], %4;" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(bar), "l"(policy)
               : "memory");
}
// Global -> shared bulk copy (async proxy) completing on an mbarrier; default L2 policy (data other
// CTAs read too).
__device__ __forceinline__ void bulk_copy(uint32_t dst, void const *src, uint32_t bytes,
                                          uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, CUtensorMap const *map, int c0, int c1,
                                            uint32_t bar, uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint "
               "[%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(policy)
               : "memory");
}
__device__ __forceinline__ void tma_load_2d_plain(uint32_t dst, CUtensorMap const *map, int c0,
                                                  int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar)
               : "memory");
}
// Before a bulk copy: the acquired generic-proxy stores of the source (global) and this CTA's
// earlier generic accesses of the destination (shared) are ordered before the copy's async-proxy
// accesses. Producer side: generic-proxy global stores of this thread, then the fence, then the
// release that publishes them, so a consumer's bulk copy (async proxy) reads the stored bytes.
__device__ __forceinline__ void fence_proxy_async_global_only() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void bulk_prefetch_l2(void const *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
// The 128-byte L2 line at p (128-byte aligned) dropped without its write-back: the caller's data
// there is dead (read for the last time, rewritten before any later read; the reads that preceded
// the drop are ordered before the release that hands the space on). In the memory model a discard
// is a weak write (of an indeterminate value, PTX ISA: discard.global.L2 "behaves like a weak write
// of an unstable indeterminate value"), so it is ordered like the thread's other weak writes:
// before the line's next writer by the same release / acquire chain, or by kernel completion:
// griddepcontrol.wait of a programmatic dependent returns only once the prerequisite grids
// completed and all their memory operations were performed and made visible to the waiting grid
// (PTX ISA: griddepcontrol), the drops included; a plain launch starts after its stream predecessor
// completed. Every next writer of a dropped line stores only after such a release / acquire or
// wait; no read of the line follows the drop before the next write.
__device__ __forceinline__ void discard_l2_line(void const *p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}
// Only rank-local dead partials are dropped (stream-K partials but lm_head's, attention item
// partials), in every call of more than 32 rows (more than one 32-token block per partial): their
// write-backs would take HBM bandwidth from the weight streams. Calls of at most 32 rows keep the
// lines: every partial is one block, the partial regions those calls write (a few MB per GEMM kind)
// are rewritten in place by the later passes that share the region and stay resident in L2, and the
// reducers start their next work (QPREP, the norm stage's owner part, the release of the next
// pass's weight stream) without the drops' line operations. No tagged-record line is dropped (a
// record line's next writer is another rank, reached only through relaxed tagged records: the layer
// stages' reduce-scatter and TP records, the commit records).
constexpr int kDiscardMinTokens = 33;
__device__ __forceinline__ void prefetch_l2_range(void const *src, uint32_t bytes) {
  uint8_t const *p = static_cast<uint8_t const *>(src);
  for (uint32_t off = 0; off < bytes; off += 16384u)
    bulk_prefetch_l2(p + off, bytes - off < 16384u ? bytes - off : 16384u);
}

// Cross-CTA hand-over (GPU scope) and cross-rank words (system scope).
__device__ __forceinline__ uint64_t ld_relaxed_gpu_u64(uint64_t const *p) {
  uint64_t v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_gpu_u64(uint64_t *p, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_relaxed_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_add_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// A counted arrival that publishes nothing (the data it counts travels as tagged words).
__device__ __forceinline__ void red_add_relaxed_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_add_release_sys(uint32_t *p, uint32_t v) {
  asm volatile("red.release.sys.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_ll(uint64_t *p, uint64_t a) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(a) : "memory");
}
__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(uint64_t const *p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// Acquire-only fence: after a strong (relaxed) read that saw a release, it completes the acquire in
// the reading thread (the thread's later accesses follow the release). Every poll of a flag that
// guards other data ends this way in the thread that observed the flag, before any CTA or warp
// barrier passes the order on to the other threads (which then issue their own acquire-only fence
// after the barrier, before their loads of the guarded data). It waits for none of the thread's own
// earlier stores.
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}
// Stores of data other ranks read: plain 16-byte stores (the release of the following counter
// publishes them).
__device__ __forceinline__ void st_global_u128(void *p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 ld_global_u128_cg(void const *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}

// One thread waits until a monotonic counter reaches this call's target (GPU scope: local
// arrivals). The polls load relaxed (strong reads); once the target is seen, an acquire-only fence
// completes the acquire (read of the arrivals' value, then fence.acquire in program order).
__device__ void wait_count(uint32_t const *counter, uint32_t target) {
  if (int32_t(ld_relaxed_gpu(counter) - target) < 0) {
    unsigned long long const start = globaltimer();
    while (int32_t(ld_relaxed_gpu(counter) - target) < 0) {
      check_deadline(start);
    }
  }
  fence_acquire_gpu();
}
// System scope: the arrivals come from other ranks.
__device__ void wait_count_sys(uint32_t const *counter, uint32_t target) {
  if (int32_t(ld_relaxed_sys_u32(counter) - target) < 0) {
    unsigned long long const start = globaltimer();
    while (int32_t(ld_relaxed_sys_u32(counter) - target) < 0) {
      check_deadline(start);
    }
  }
  fence_acquire_sys(); // (the strong read of the arrivals, then the acquire-only fence)
}
// Poll a tagged word (payload | tag << 32) until its tag is `tag`; returns the payload.
__device__ __forceinline__ uint32_t wait_tagged(uint64_t const *word, uint32_t tag) {
  uint64_t w = ld_relaxed_sys_u64(word);
  if (uint32_t(w >> 32) != tag) {
    unsigned long long const start = globaltimer();
    do {
      check_deadline(start);
      w = ld_relaxed_sys_u64(word);
    } while (uint32_t(w >> 32) != tag);
  }
  return uint32_t(w);
}

template <class T> __device__ __forceinline__ T *at(uint8_t *base, size_t offset) {
  return reinterpret_cast<T *>(base + offset);
}
// The unpacked reduce-scatter record (two BF16 and a 32-bit tag per word) of (stage, sender, own
// tile, token, column pair) of a call of at most kPackMinTokens rows: one slot for every stage, in
// a region of its own (kRsRecordsSmall, layout.h); the rows of a (sender, tile) at a stride of
// kPackMinTokens rows. (Larger calls: the packed words, rs_word.)
__device__ __forceinline__ uint64_t *rs_record(uint8_t *arena, int sender, int tt, int token,
                                               int pair) {
  return at<uint64_t>(arena, kRsRecordsSmall) +
         ((size_t(sender) * kOwnTiles + tt) * kPackMinTokens + token) * (kTileRows / 2) + pair;
}
// The tag of a reduce-scatter record: the stage-qualified TP-sum tag (sum_generation; the region
// holds these records only).
__device__ __forceinline__ uint64_t rs_tag(uint32_t gen) { return uint64_t(gen) << 32; }
// Tagged 8-byte records, two per access (each word single-copy atomic: its tag and payload land
// together).
__device__ __forceinline__ void st_ll2(uint64_t *p, uint64_t a, uint64_t b) {
  asm volatile("st.relaxed.sys.global.v2.u64 [%0], {%1, %2};" ::"l"(p), "l"(a), "l"(b) : "memory");
}
__device__ __forceinline__ void ld_ll2(uint64_t const *p, uint64_t &a, uint64_t &b) {
  asm volatile("ld.relaxed.sys.global.v2.u64 {%0, %1}, [%2];"
               : "=l"(a), "=l"(b)
               : "l"(p)
               : "memory");
}
// Two tagged 8-byte words of this rank's own CTAs at GPU scope (QPREP's q / k words, op_gemm.cuh),
// each element single-copy atomic.
__device__ __forceinline__ void ld_relaxed_gpu_v2_u64(uint64_t const *p, uint64_t &a, uint64_t &b) {
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
               : "=l"(a), "=l"(b)
               : "l"(p)
               : "memory");
}
// Packed records of the layer stages' TP hand-off (the reduce-scatter partials and the TP sums) of
// calls of at least kQuadMinTokens rows (smaller packed calls: the seven-value pairs below):
// fifteen BF16 values per 32-byte quad of four 8-byte words (two 16-byte pairs), each word carrying
// a 4-bit tag in its top bits. Quad G of a 128-column tile row holds the row's columns 15 G .. 15 G
// + 14 (quad 8: columns 120 .. 127 and zeros); with v_i the BF16 bits of column 15 G + i and s =
// v12 | v13 << 16 | v14 << 32 (48 bits), word k (0 .. 3) of the quad is
//   tag << 60 | ((s >> 12 k) & 0xfff) << 48 | v(3 k + 2) << 32 | v(3 k + 1) << 16 | v(3 k).
// Pair 0 of a quad (words 0, 1) carries v0 .. v5, v12 and the low byte of v13; pair 1 (words 2, 3)
// carries v6 .. v11, the high byte of v13 and v14. A pair is written by one 16-byte store and read
// by one 16-byte load; every 8-byte word is single-copy atomic, so a reader sees a word's tag and
// payload of the same write, and it takes a value only once every word holding a part of it carries
// the expected tag. A reduce-scatter token row's words sit at a stride of kTileWordStride words
// (tp_word: the TP rows).
constexpr int kTileQuads = (kTileRows + 14) / 15; // 9
constexpr int kTileWordPairs = 2 * kTileQuads;    // 18
constexpr int kTileWords = 4 * kTileQuads;        // 36
constexpr int kTileWordStride = 48;               // (384 bytes: whole 128-byte lines)
constexpr uint64_t kPackTagMask = 0xf000000000000000ull;
static_assert(15 * kTileQuads >= kTileRows && kTileWordStride >= kTileWords &&
                  kTileWordStride * 8 % 128 == 0,
              "packed tile rows");
// Pair h of a quad from its six main values m[0 .. 5] (columns 6 h .. 6 h + 5 of the quad) and its
// 24 bits of s (sp = (s >> 24 h) & 0xffffff), under `tag` (bits 60-63).
__device__ __forceinline__ void pack_quad_pair(uint64_t tag, uint32_t const (&m)[6], uint32_t sp,
                                               uint64_t &w0, uint64_t &w1) {
  w0 = tag | (uint64_t(sp & 0xfffu) << 48) | (uint64_t(m[2]) << 32) | uint64_t((m[1] << 16) | m[0]);
  w1 = tag | (uint64_t((sp >> 12) & 0xfffu) << 48) | (uint64_t(m[5]) << 32) |
       uint64_t((m[4] << 16) | m[3]);
}
// The 24 bits of s a pair carries.
__device__ __forceinline__ uint32_t quad_pair_sp(uint64_t w0, uint64_t w1) {
  return uint32_t((w0 >> 48) & 0xfffu) | (uint32_t((w1 >> 48) & 0xfffu) << 12);
}
// The seven-value pair form of calls of fewer than kQuadMinTokens rows (at most one token per owner
// CTA on a grid of at least 148 CTAs, more on smaller grids: tokens c, c + grid, ..; where the
// quad's cross-lane exchange of its spread bits costs more than its smaller bytes save): pair p of
// a tile row holds columns 7 p .. 7 p + 6 (pair 18: columns 126, 127 and zeros), word 0 = tag << 60
// | (v6 & 0xff) << 48 | v2 << 32 | v1 << 16 | v0, word 1 = tag << 60 | (v6 >> 8) << 48 | v5 << 32 |
// v4 << 16 | v3 (bits 56-59 zero): the same stage tag, in the same bits, as the quads'.
constexpr int kQuadMinTokens = 148;
constexpr int kTileWordPairs7 = (kTileRows + 6) / 7; // 19
constexpr int kTileWords7 = 2 * kTileWordPairs7;     // 38
static_assert(7 * kTileWordPairs7 >= kTileRows && kTileWordStride >= kTileWords7,
              "seven-value tile rows");
__device__ __forceinline__ void pack_pair7(uint64_t tag, uint32_t const (&v)[7], uint64_t &w0,
                                           uint64_t &w1) {
  w0 =
      tag | (uint64_t(v[6] & 0xffu) << 48) | (uint64_t(v[2]) << 32) | uint64_t((v[1] << 16) | v[0]);
  w1 = tag | (uint64_t(v[6] >> 8) << 48) | (uint64_t(v[5]) << 32) | uint64_t((v[4] << 16) | v[3]);
}
// Value i (0 .. 6) of a seven-value pair as FP32 (i a constant after unrolling).
__device__ __forceinline__ float pair7_value(uint64_t w0, uint64_t w1, int i) {
  uint32_t const b = i < 3   ? uint32_t(w0 >> (16 * i))
                     : i < 6 ? uint32_t(w1 >> (16 * (i - 3)))
                             : uint32_t(((w0 >> 48) & 0xffu) | (((w1 >> 48) & 0xffu) << 8));
  return bf2f(uint16_t(b));
}
// Main value i (0 .. 5) of a pair as FP32 (i a constant after unrolling).
__device__ __forceinline__ float quad_pair_main(uint64_t w0, uint64_t w1, int i) {
  return bf2f(uint16_t(i < 3 ? (w0 >> (16 * i)) : (w1 >> (16 * (i - 3)))));
}
// Value j (0 .. 14) of a quad (words q0 .. q3) as FP32 (j a constant after unrolling).
__device__ __forceinline__ float quad_value(uint64_t q0, uint64_t q1, uint64_t q2, uint64_t q3,
                                            int j) {
  if (j < 6)
    return quad_pair_main(q0, q1, j);
  if (j < 12)
    return quad_pair_main(q2, q3, j - 6);
  uint64_t const sq = uint64_t(quad_pair_sp(q0, q1)) | (uint64_t(quad_pair_sp(q2, q3)) << 24);
  return bf2f(uint16_t(sq >> (16 * (j - 12))));
}
static_assert(size_t(kTp) * kOwnTiles * kRsLlTokens * kTileWordStride * 8 <= kRsRecParityBytes,
              "packed reduce-scatter records fit the slot");
// The packed reduce-scatter record word j of (sender, own tile, token) of a call of `tokens` <=
// kRsLlTokens rows: one slot for every stage; the rows of a (sender, tile) at the call's row stride
// (kRsSmallTokens up to that many rows, else kRsLlTokens).
__device__ __forceinline__ uint64_t *rs_word(uint8_t *arena, int tokens, int sender, int tt,
                                             int token, int j) {
  size_t const stride = tokens <= kRsSmallTokens ? size_t(kRsSmallTokens) : size_t(kRsLlTokens);
  return at<uint64_t>(arena, kRsRecords) +
         ((size_t(sender) * kOwnTiles + tt) * stride + token) * kTileWordStride + j;
}
__device__ __forceinline__ uint32_t *counter(uint8_t *arena, int line) {
  return at<uint32_t>(arena, kCounters + size_t(line) * 128);
}
// 16-byte chunk stores into an activation stage block (act_data_off): the 32 values of group `grp`
// of token `token` as two chunks.
__device__ __forceinline__ void act_store_group(uint8_t *act, int cap, int token, int grp, uint4 lo,
                                                uint4 hi) {
  *reinterpret_cast<uint4 *>(act + act_data_off(cap, token, grp * kScaleBlock)) = lo;
  *reinterpret_cast<uint4 *>(act + act_data_off(cap, token, grp * kScaleBlock + 16)) = hi;
}

struct Ctx {
  Args const &a;
  uint8_t *arena;   // this rank's
  uint8_t *scratch; // this rank's local scratch
  uint8_t *smem;
  SmemMisc *misc;
  uint32_t epoch; // this call's generation, 1-based
  int cta, grid, tid, warp, lane;
};
// The tag of the TP sum of norm stage `stage` (1 .. 10) of this call, carried by its reduce-scatter
// and TP records: the stage in the top four bits, the low 28 bits of the call generation below
// them. Different stages never share a tag (their stage bits differ); no tag is 0 (the zeroed
// arena). A record word's previous value is always another stage's (layout.h: every call rewrites
// stages 1 .. 10 of the same words in order), so a stage-s tag of an older call is never visible to
// a reader.
static_assert(kSumStages <= 16, "the stage fits the tag's top four bits");
__device__ __forceinline__ uint32_t sum_generation(Ctx const &c, int stage) {
  return (uint32_t(stage) << 28) | (c.epoch & 0x0fffffffu);
}
// The 4-bit tag of a packed record word (in bits 60-63): the stage (1 .. 10); never 0 (the zeroed
// arena). The same structural argument as for sum_generation: a word's previous value is another
// stage's (every call rewrites stages 1 .. 10 of the same words in order, and a reader's previous
// read of the word saw its stage s - 1 write), so the stage alone rejects every stale word; no call
// bits are needed.
__device__ __forceinline__ uint64_t pack_tag(int stage) { return uint64_t(uint32_t(stage)) << 60; }

} // namespace
} // namespace dspark_draft
