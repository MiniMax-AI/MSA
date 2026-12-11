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
// Tagged records of 32 bytes: four 8-byte words, each 56 data bits (low) and its own 8-bit tag
// (high): the call generation's low 7 bits with the top bit set, never the zeroed arena's 0. 8-byte
// aligned accesses are single-copy atomic, so a reader that sees the tag in a word also sees its
// data (no sender fence and no separate flag; any data bit pattern, NaN/Inf included, is valid). A
// record carries 28 payload bytes (seven 32-bit words, little-endian) and is written with one
// 32-byte access. Every record is written exactly once per call and its receiver clears it after
// use (a call before its slot's next writer runs), so a slot holds either zero or this call's
// record: a tag match never comes from an older call, also once the 7-bit generation wraps.
constexpr int kRecordBytes = 32, kRecordPayload = 28;
__device__ __forceinline__ uint64_t record_tag56(uint32_t generation) {
  return uint64_t((generation & 0x7fu) | 0x80u) << 56;
}
__device__ __forceinline__ void store_record(uint8_t *p, uint32_t const (&y)[7],
                                             uint32_t generation) {
  uint64_t const t = record_tag56(generation);
  uint64_t const w0 = t | uint64_t(y[0]) | (uint64_t(y[1] & 0xffffffu) << 32);
  uint64_t const w1 =
      t | uint64_t(y[1] >> 24) | (uint64_t(y[2]) << 8) | (uint64_t(y[3] & 0xffffu) << 40);
  uint64_t const w2 =
      t | uint64_t(y[3] >> 16) | (uint64_t(y[4]) << 16) | (uint64_t(y[5] & 0xffu) << 48);
  uint64_t const w3 = t | uint64_t(y[5] >> 8) | (uint64_t(y[6]) << 24);
  asm volatile("st.relaxed.sys.global.v4.u64 [%0],{%1,%2,%3,%4};" ::"l"(p), "l"(w0), "l"(w1),
               "l"(w2), "l"(w3)
               : "memory");
}
__device__ __forceinline__ bool load_record(uint8_t const *p, uint32_t generation,
                                            uint32_t (&y)[7]) {
  uint64_t w0, w1, w2, w3;
  asm volatile("ld.relaxed.sys.global.v4.u64 {%0,%1,%2,%3},[%4];"
               : "=l"(w0), "=l"(w1), "=l"(w2), "=l"(w3)
               : "l"(p)
               : "memory");
  y[0] = uint32_t(w0);
  y[1] = uint32_t(w0 >> 32) & 0xffffffu | (uint32_t(w1) << 24);
  y[2] = uint32_t(w1 >> 8);
  y[3] = uint32_t(w1 >> 40) & 0xffffu | (uint32_t(w2) << 16);
  y[4] = uint32_t(w2 >> 16);
  y[5] = uint32_t(w2 >> 48) & 0xffu | (uint32_t(w3) << 8);
  y[6] = uint32_t(w3 >> 24);
  uint64_t const t = record_tag56(generation), m = 0xff00000000000000ull;
  return ((w0 & m) == t) & ((w1 & m) == t) & ((w2 & m) == t) & ((w3 & m) == t);
}
// Half h of a record (words 2 h and 2 h + 1: payload bytes 14 h .. 14 h + 13, seven 16-bit values)
// with 16-byte accesses, so that two threads poll, clear and write the halves of one record (every
// word keeps its own tag). The seven values as a stream: v[0..2] the pairs (0, 1), (2, 3), (4, 5),
// v[3] value 6 (high half zero).
__device__ __forceinline__ bool load_half(uint8_t const *p, uint32_t generation, uint32_t (&v)[4]) {
  uint64_t w0, w1;
  asm volatile("ld.relaxed.sys.global.v2.u64 {%0,%1},[%2];"
               : "=l"(w0), "=l"(w1)
               : "l"(p)
               : "memory");
  uint32_t const lo0 = uint32_t(w0), hi0 = uint32_t(w0 >> 32), lo1 = uint32_t(w1),
                 hi1 = uint32_t(w1 >> 32);
  v[0] = lo0;
  v[1] = (hi0 & 0xffffffu) | (lo1 << 24);
  v[2] = (lo1 >> 8) | (hi1 << 24);
  v[3] = (hi1 >> 8) & 0xffffu;
  uint64_t const t = record_tag56(generation), m = 0xff00000000000000ull;
  return ((w0 & m) == t) & ((w1 & m) == t);
}
__device__ __forceinline__ void store_half(uint8_t *p, uint32_t const (&v)[4],
                                           uint32_t generation) {
  uint64_t const t = record_tag56(generation);
  uint64_t const w0 = t | uint64_t(v[0]) | (uint64_t(v[1] & 0xffffffu) << 32);
  uint64_t const w1 =
      t | uint64_t(v[1] >> 24) | (uint64_t(v[2]) << 8) | (uint64_t(v[3] & 0xffffu) << 40);
  asm volatile("st.relaxed.sys.global.v2.u64 [%0],{%1,%2};" ::"l"(p), "l"(w0), "l"(w1) : "memory");
}
// Waits until the 8-byte word at p carries this call's tag, with four loads in flight about a
// quarter round trip apart (the wait ends about half a round trip after the word lands instead of
// up to a full one). A hint only: whoever reads the records after it checks their tags itself.
__device__ __forceinline__ uint64_t load_word(uint8_t const *p) {
  uint64_t w;
  asm volatile("ld.relaxed.sys.global.u64 %0,[%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ void wait_tagged(uint8_t const *p, uint32_t generation) {
  constexpr unsigned kGap = 96;
  uint64_t const t = record_tag56(generation), m = 0xff00000000000000ull;
  uint64_t w0 = load_word(p);
  __nanosleep(kGap);
  uint64_t w1 = load_word(p);
  __nanosleep(kGap);
  uint64_t w2 = load_word(p);
  __nanosleep(kGap);
  uint64_t w3 = load_word(p);
  while (true) {
    if ((w0 & m) == t)
      return;
    w0 = load_word(p);
    if ((w1 & m) == t)
      return;
    w1 = load_word(p);
    if ((w2 & m) == t)
      return;
    w2 = load_word(p);
    if ((w3 & m) == t)
      return;
    w3 = load_word(p);
  }
}
// Zero-backs as relaxed.sys (morally strong, like the remote writers' stores): a zero-back and a
// later call's remote write of the same 64-bit elements never form a data race.
__device__ __forceinline__ void clear_half(uint8_t *p) {
  asm volatile("st.relaxed.sys.global.v2.u64 [%0],{%1,%1};" ::"l"(p), "l"(0ull) : "memory");
}
// A consumed record of this rank's arena back to zero (relaxed.sys zero-back).
__device__ __forceinline__ void clear_record(uint8_t *p) {
  asm volatile("st.relaxed.sys.global.v4.u64 [%0],{%1,%1,%1,%1};" ::"l"(p), "l"(0ull) : "memory");
}
__device__ __forceinline__ void store_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void store_relaxed_sys(uint32_t *p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_release_sys(uint32_t *p, uint32_t v) {
  asm volatile("red.release.sys.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_relaxed_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void add_relaxed_sys(uint32_t *p, uint32_t v) {
  asm volatile("red.relaxed.sys.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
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
__device__ __forceinline__ void all_sync() { asm volatile("bar.sync 4,384;" ::: "memory"); }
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

// L2 prefetches of data this call reads later (weights, the residual): hints only, consumed within
// the call.
__device__ __forceinline__ void prefetch_l2(void const *p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void prefetch_tile_5d(CUtensorMap const *map, int c0, int c1, int c2,
                                                 int c3, int c4) {
  asm volatile("cp.async.bulk.prefetch.tensor.5d.L2.global.tile [%0,{%1,%2,%3,%4,%5}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4)
               : "memory");
}
__device__ __forceinline__ void prefetch_tile_3d(CUtensorMap const *map, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0,{%1,%2,%3}];" ::"l"(map),
               "r"(c0), "r"(c1), "r"(c2)
               : "memory");
}

// Bulk copy of `bytes` (a multiple of 16) from shared memory to global memory (a peer's arena
// included).
__device__ __forceinline__ void bulk_store(void *dst, void const *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0],[%1],%2;" ::"l"(dst),
               "r"(smem_address(src)), "r"(bytes)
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
// SwiGLU-OAI in the shared expert's fast-math semantics: BF16-rounded gate/up, clamped, approximate
// sigmoid reciprocal, flush-to-zero products, and a BF16-rounded result before MXFP8 quantization.
__device__ __forceinline__ float activation(float gate, float up) {
  // Both BF16 roundings in one cvt.rn.bf16x2 (RNE like m3::bf16_round; a NaN's payload is
  // irrelevant: the clamps map it to 7 and -7).
  uint32_t rounded;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(rounded) : "f"(gate), "f"(up));
  gate = fminf(__uint_as_float(rounded & 0xffff0000u), 7.f);
  up = fminf(fmaxf(__uint_as_float(rounded << 16), -7.f), 7.f);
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
