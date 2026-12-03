#pragma once
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"
#include "include/sm100/common/m3_numeric.cuh"

// Synchronization, TMA and tcgen05 primitives (those of the mega MoE's MXFP8 shared expert).
namespace DENSE_NS::kernels {

__device__ __forceinline__ uint32_t smem_address(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint8_t *own_arena(Args const &a) { return a.arena[a.rank]; }
__device__ __forceinline__ uint32_t *line(uint8_t *arena, size_t offset, int index) {
  return reinterpret_cast<uint32_t *>(arena + offset + size_t(index) * kLine);
}

// ----- flags and counters -----
// A flag carries its call's tag: the generation with the top bit set, never the zeroed arena's
// value (for every generation, including when the generation wraps) and different from the previous
// call's tag. A flag's writer can never be a call ahead of its readers (each flag below states
// why), so its readers wait for equality. Counters advance by a fixed amount a call; their compares
// are wrap-safe.
__device__ __forceinline__ uint32_t tag_of(uint32_t generation) { return generation | 0x80000000u; }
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
__device__ __forceinline__ uint32_t load_relaxed_sys(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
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
__device__ __forceinline__ void add_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_relaxed_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
// Polls are acquire loads: the one that sees the target synchronizes with the publishing release
// (no second round trip for a separate acquire load).
__device__ __forceinline__ void wait_gpu(uint32_t const *p, uint32_t target) {
  while (int32_t(load_acquire_gpu(p) - target) < 0)
    __nanosleep(32);
}
// Relaxed polls only, for a caller that follows with a fence of acquire semantics (relaxed read +
// fence.acq_rel is an acquire pattern): no second round trip for an acquire load.
__device__ __forceinline__ void poll_gpu(uint32_t const *p, uint32_t target) {
  while (int32_t(load_relaxed_gpu(p) - target) < 0)
    __nanosleep(32);
}
__device__ __forceinline__ void wait_sys(uint32_t const *p, uint32_t target) {
  while (int32_t(load_acquire_sys(p) - target) < 0)
    __nanosleep(32);
}
// Flags (tag_of): acquire polls until the tag is seen (the writer is never a call ahead).
__device__ __forceinline__ void wait_tag_gpu(uint32_t const *p, uint32_t tag) {
  while (load_acquire_gpu(p) != tag)
    __nanosleep(32);
}
__device__ __forceinline__ void wait_tag_sys(uint32_t const *p, uint32_t tag) {
  while (load_acquire_sys(p) != tag)
    __nanosleep(32);
}

// ----- sealed 64-bit elements (layout.hpp): four BF16 values stored complemented, never zero;
// written and polled as .v2.b64 vectors at system scope, each element validated on its own (vector
// accesses are per-element accesses) ----- The value actually sent (and written to this rank's own
// output, so that the group stays bitwise identical): the one value whose complement is zero, four
// 0xFFFF NaNs, has its first value's NaN payload replaced by 0x7FFF.
__device__ __forceinline__ uint64_t sendable(uint64_t x) { return x == ~0ull ? x ^ 0x8000ull : x; }
__device__ __forceinline__ void store_sealed(void *p, uint64_t x, uint64_t y) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(~sendable(x)),
               "l"(~sendable(y))
               : "memory");
}
// Raw (still sealed) elements: zero while not yet written.
__device__ __forceinline__ void load_sealed(void const *p, uint64_t &x, uint64_t &y) {
  asm volatile("ld.relaxed.sys.global.v2.b64 {%0, %1}, [%2];"
               : "=l"(x), "=l"(y)
               : "l"(p)
               : "memory");
}
// Single sealed elements (the input exchange): a complemented, never-zero 64-bit value; zero while
// not yet written.
__device__ __forceinline__ void store_sealed64(void *p, uint64_t x) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(~x) : "memory");
}
__device__ __forceinline__ uint64_t load_sealed64(void const *p) {
  uint64_t x;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
  return x;
}
__device__ __forceinline__ void clear_sealed64(void *p) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(0ull) : "memory");
}
// The consumer's zero-back (its own arena; the next write of the slot is two calls later, see
// layout.hpp).
__device__ __forceinline__ void clear_sealed(void *p) {
  // Morally strong (relaxed, system scope) like the producers' stores: the zero-back is ordered
  // with the next producer's store by the PTX model's coherence order, not only physically.
  asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(0ull), "l"(0ull)
               : "memory");
}

// ----- CTA barriers -----
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1,256;" ::: "memory"); }
__device__ __forceinline__ void producer_sync() { asm volatile("bar.sync 2,128;" ::: "memory"); }
__device__ __forceinline__ void epilogue_sync() { asm volatile("bar.sync 3,128;" ::: "memory"); }
// Every thread of the CTA (the FC1 activation, which the producer warps join).
__device__ __forceinline__ void all_sync() { asm volatile("bar.sync 6,384;" ::: "memory"); }
// The pack's publishes: the consumers arrive once their local stores (barrier 4), then their peer
// copies (barrier 5) are issued and go on without waiting; producer warp 3 waits on each and
// publishes (no consumer waits on a fence).
__device__ __forceinline__ void pack_local_arrive() {
  asm volatile("bar.arrive 4,288;" ::: "memory");
}
__device__ __forceinline__ void pack_local_wait() { asm volatile("bar.sync 4,288;" ::: "memory"); }
// The input decoders (producer warps 1..3).
__device__ __forceinline__ void decode_sync() { asm volatile("bar.sync 5,96;" ::: "memory"); }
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

// ----- plain loads and L2 prefetch -----
// Issued where written (volatile): batched loads are placed ahead of the barriers they overlap.
__device__ __forceinline__ uint4 load_nc(void const *p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// L2-coherent load of data another CTA or rank published (after an acquire).
__device__ __forceinline__ uint4 load_cg(void const *p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}
// Bulk L2 prefetch of `bytes` (a multiple of 16) of this call's operands, consumed later in the
// same call.
__device__ __forceinline__ void prefetch_l2(void const *p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(p), "r"(bytes) : "memory");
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
// The same box into this CTA and the cluster peers of `mask` (same shared offsets; each CTA's
// barrier at `barrier` receives the box's bytes).
__device__ __forceinline__ void tma_load_5d_multicast(void *dst, CUtensorMap const *map, int c0,
                                                      int c1, int c2, int c3, int c4,
                                                      uint32_t barrier, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "multicast::cluster."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5,%6}],[%7],%8,%9;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(barrier), "h"(mask),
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
__device__ __forceinline__ void tma_load_4d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            int c2, int c3, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3,%4,%5}],[%6];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ void tma_load_3d_multicast(void *dst, CUtensorMap const *map, int c0,
                                                      int c1, int c2, uint32_t barrier,
                                                      uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "multicast::cluster "
               "[%0],[%1,{%2,%3,%4}],[%5],%6;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier), "h"(mask)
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
// One arrival on the barrier at `barrier` of every CTA of `mask` once this thread's prior tcgen05
// operations retired.
__device__ __forceinline__ void tc_commit_multicast(uint32_t barrier, uint16_t mask) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::"
               "cluster.b64 [%0], %1;" ::"r"(barrier),
               "h"(mask)
               : "memory");
}
// The cluster barrier in two halves: a thread arrives (releasing its prior writes) and later waits
// for every thread of the cluster to have arrived (acquiring theirs).
__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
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
// Sixteen TMEM columns of this warp's lane quadrant: column 4 k + j <- word k of v[j] (four rows'
// 16-byte scale chunks, i.e. four K128 pages of the native 32x128b scale panel).
__device__ __forceinline__ void store_scales16(uint32_t address, uint4 const (&v)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(address),
               "r"(v[0].x), "r"(v[1].x), "r"(v[2].x), "r"(v[3].x), "r"(v[0].y), "r"(v[1].y),
               "r"(v[2].y), "r"(v[3].y), "r"(v[0].z), "r"(v[1].z), "r"(v[2].z), "r"(v[3].z),
               "r"(v[0].w), "r"(v[1].w), "r"(v[2].w), "r"(v[3].w)
               : "memory");
}
// Thirty-two TMEM columns of this warp's lane quadrant, two 128-row panels a page: column 8 k + j
// <- word k of a[j], column 8 k + 4 + j <- word k of b[j] (four pages of the rows 0..127 and
// 128..255 panels).
__device__ __forceinline__ void store_scales32(uint32_t address, uint4 const (&a)[4],
                                               uint4 const (&b)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
               "r"(a[0].x), "r"(a[1].x), "r"(a[2].x), "r"(a[3].x), "r"(b[0].x), "r"(b[1].x),
               "r"(b[2].x), "r"(b[3].x), "r"(a[0].y), "r"(a[1].y), "r"(a[2].y), "r"(a[3].y),
               "r"(b[0].y), "r"(b[1].y), "r"(b[2].y), "r"(b[3].y), "r"(a[0].z), "r"(a[1].z),
               "r"(a[2].z), "r"(a[3].z), "r"(b[0].z), "r"(b[1].z), "r"(b[2].z), "r"(b[3].z),
               "r"(a[0].w), "r"(a[1].w), "r"(a[2].w), "r"(a[3].w), "r"(b[0].w), "r"(b[1].w),
               "r"(b[2].w), "r"(b[3].w)
               : "memory");
}
// Read-only (call-constant) 16-byte load through the L1 path: the four lane quadrants' warps read
// the same rows.
__device__ __forceinline__ uint4 load_ro(void const *p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ void store_tmem8(uint32_t address, uint32_t x0, uint32_t y0, uint32_t z0,
                                            uint32_t w0, uint32_t x1, uint32_t y1, uint32_t z1,
                                            uint32_t w1) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(address),
      "r"(x0), "r"(y0), "r"(z0), "r"(w0), "r"(x1), "r"(y1), "r"(z1), "r"(w1)
      : "memory");
}

// ----- numerics (the shared expert's) -----
__device__ __forceinline__ float mul_ftz(float x, float y) {
  float z;
  asm("mul.ftz.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
  return z;
}
// Two values rounded to BF16 (round to nearest even) in one instruction: hi to the upper half, lo
// to the lower.
__device__ __forceinline__ uint32_t bf16x2_rn_hi_lo(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// SwiGLU-OAI in the shared expert's fast-math semantics: BF16-rounded gate/up, clamped, approximate
// sigmoid reciprocal, flush-to-zero products, and a BF16-rounded result before MXFP8 quantization.
__device__ __forceinline__ float activation(float gate, float up) {
  gate = fminf(m3::bf16_round(gate), 7.f);
  up = fminf(fmaxf(m3::bf16_round(up), -7.f), 7.f);
  float const sigmoid = __fdividef(1.f, 1.f + __expf(-1.702f * gate));
  return m3::bf16_round(mul_ftz(mul_ftz(gate, sigmoid), up + 1.f));
}
// The same activation with gate and up rounded to BF16 by one cvt.rn.bf16x2.f32 (round to nearest
// even, bit-identical to m3::bf16_round for every non-NaN value including subnormals and
// infinities; a NaN gate or up is clamped to 7 / -7 by fminf / fmaxf either way, so its payload
// never matters). The result keeps m3::bf16_round.
__device__ __forceinline__ float activation_paired(float gate_raw, float up_raw) {
  uint32_t const both = bf16x2_rn_hi_lo(gate_raw, up_raw);
  float const gate = fminf(__uint_as_float(both & 0xffff0000u), 7.f);
  float const up = fminf(fmaxf(__uint_as_float(both << 16), -7.f), 7.f);
  float const sigmoid = __fdividef(1.f, 1.f + __expf(-1.702f * gate));
  return m3::bf16_round(mul_ftz(mul_ftz(gate, sigmoid), up + 1.f));
}
// MXFP8 quantization of one 32-value group held one value per lane of a full warp: the group amax
// follows fmaxf semantics for exceptional values too; scale = UE8M0 round-up of amax / 448.
__device__ __forceinline__ void quantize_group(float value, uint8_t &code, uint8_t &scale) {
  int const magnitude = __float_as_int(fabsf(value));
  int const ordered = magnitude > 0x7f800000 ? -1 : magnitude;
  float const amax = __int_as_float(__reduce_max_sync(0xffffffffu, ordered));
  scale = m3::ue8m0_up(amax * (1.f / 448.f));
  code = m3::to_e4m3(value * m3::input_inv_scale(scale));
}
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint64_t pair_bits(float lo, float hi) {
  return uint64_t(__float_as_uint(lo)) | (uint64_t(__float_as_uint(hi)) << 32);
}
__device__ __forceinline__ uint64_t expand_pair(uint32_t bits) {
  return uint64_t(bits << 16) | (uint64_t(bits & 0xffff0000u) << 32);
}
// Rank-ordered FP32 sum of eight packed BF16 pairs, rounded to BF16 once, then the residual added
// in FP32 and rounded once more (the mega MoE's combine).
__device__ __forceinline__ uint32_t reduce_pair(uint32_t const (&bits)[WORLD], float residual_lo,
                                                float residual_hi) {
  uint64_t total = 0;
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    uint64_t const r = expand_pair(bits[q]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
  }
  uint32_t const reduced =
      bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
  uint64_t output = expand_pair(reduced);
  uint64_t const residual = pair_bits(residual_lo, residual_hi);
  asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
  return bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
}
} // namespace DENSE_NS::kernels
