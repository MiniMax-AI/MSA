#pragma once
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/layout.hpp"
#include "include/sm100/common/m3_numeric.cuh"

// Synchronization, TMA and tcgen05 primitives (those of the mega MoE's MXFP8 shared expert).
namespace mega_dense_mlp_b2::kernels {

__device__ __forceinline__ uint32_t smem_address(void const *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint8_t *own_arena(Args const &a) { return a.arena[a.rank]; }
__device__ __forceinline__ uint32_t *line(uint8_t *arena, size_t offset, int index) {
  return reinterpret_cast<uint32_t *>(arena + offset + size_t(index) * kLine);
}

__device__ __forceinline__ uint32_t load_relaxed_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// ----- flags of one rank: every value is a call generation; compares are wrap-safe -----
__device__ __forceinline__ uint32_t load_acquire_gpu(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void store_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void wait_gpu(uint32_t const *p, uint32_t target) {
  while (int32_t(load_acquire_gpu(p) - target) < 0)
    __nanosleep(32);
}

// ----- LL words: {32 data bits, 32-bit call generation} as one 64-bit store, single-copy atomic
// for morally strong (relaxed, scoped) accesses; a 16-byte vector carries two independent words. A
// reader that sees its generation in a word reads that word's data; data bits are never compared,
// so every payload (NaN/Inf included) is valid. ----- The 32-bit tag of a call generation: bit 31
// always set, so no generation (wrapped ones included) ever carries the zeroed arena's tag 0;
// generations g and g' share a tag only if g = g' mod 2^31, and a record is overwritten at most two
// generations after its previous use.
__device__ __forceinline__ uint32_t ll_tag(uint32_t generation) { return generation | 0x80000000u; }
__device__ __forceinline__ uint64_t ll_word(uint32_t data, uint32_t generation) {
  return uint64_t(data) | (uint64_t(ll_tag(generation)) << 32);
}
__device__ __forceinline__ void st_ll_gpu(void *p, uint32_t d0, uint32_t d1, uint32_t generation) {
  asm volatile("st.relaxed.gpu.global.v2.b64 [%0],{%1,%2};" ::"l"(p), "l"(ll_word(d0, generation)),
               "l"(ll_word(d1, generation))
               : "memory");
}
__device__ __forceinline__ void st_ll_sys(void *p, uint32_t d0, uint32_t d1, uint32_t generation) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0],{%1,%2};" ::"l"(p), "l"(ll_word(d0, generation)),
               "l"(ll_word(d1, generation))
               : "memory");
}
__device__ __forceinline__ void st_ll1_gpu(void *p, uint32_t d, uint32_t generation) {
  asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(p), "l"(ll_word(d, generation))
               : "memory");
}
__device__ __forceinline__ void st_ll1_sys(void *p, uint32_t d, uint32_t generation) {
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(ll_word(d, generation))
               : "memory");
}
// {data 0, generation 0, data 1, generation 1}
__device__ __forceinline__ uint4 ld_ll_gpu(void const *p) {
  uint64_t lo, hi;
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1},[%2];"
               : "=l"(lo), "=l"(hi)
               : "l"(p)
               : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
__device__ __forceinline__ uint4 ld_ll_sys(void const *p) {
  uint64_t lo, hi;
  asm volatile("ld.relaxed.sys.global.v2.b64 {%0,%1},[%2];"
               : "=l"(lo), "=l"(hi)
               : "l"(p)
               : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
// 32-byte LL vectors (four words, one full L2 sector): data in `data`, generations in `tags`.
__device__ __forceinline__ void ld_ll4_gpu(void const *p, uint4 &data, uint4 &tags) {
  uint64_t x, y, z, w;
  asm volatile("ld.relaxed.gpu.global.v4.b64 {%0,%1,%2,%3},[%4];"
               : "=l"(x), "=l"(y), "=l"(z), "=l"(w)
               : "l"(p)
               : "memory");
  data = make_uint4(uint32_t(x), uint32_t(y), uint32_t(z), uint32_t(w));
  tags = make_uint4(uint32_t(x >> 32), uint32_t(y >> 32), uint32_t(z >> 32), uint32_t(w >> 32));
}
__device__ __forceinline__ void ld_ll4_sys(void const *p, uint4 &data, uint4 &tags) {
  uint64_t x, y, z, w;
  asm volatile("ld.relaxed.sys.global.v4.b64 {%0,%1,%2,%3},[%4];"
               : "=l"(x), "=l"(y), "=l"(z), "=l"(w)
               : "l"(p)
               : "memory");
  data = make_uint4(uint32_t(x), uint32_t(y), uint32_t(z), uint32_t(w));
  tags = make_uint4(uint32_t(x >> 32), uint32_t(y >> 32), uint32_t(z >> 32), uint32_t(w >> 32));
}
__device__ __forceinline__ bool ll4_ready(uint4 const &tags, uint32_t generation) {
  uint32_t const tag = ll_tag(generation);
  return (tags.x == tag) & (tags.y == tag) & (tags.z == tag) & (tags.w == tag);
}
__device__ __forceinline__ void wait_ll4_gpu(uint4 &data, uint4 &tags, void const *p,
                                             uint32_t generation) {
  while (!ll4_ready(tags, generation))
    ld_ll4_gpu(p, data, tags);
}
__device__ __forceinline__ void wait_ll4_sys(uint4 &data, uint4 &tags, void const *p,
                                             uint32_t generation) {
  while (!ll4_ready(tags, generation)) {
    __nanosleep(32);
    ld_ll4_sys(p, data, tags);
  }
}
__device__ __forceinline__ void poll_ll4_gpu(void const *p, uint32_t generation) {
  uint4 data, tags;
  ld_ll4_gpu(p, data, tags);
  wait_ll4_gpu(data, tags, p, generation);
}
__device__ __forceinline__ void poll_ll4_sys(void const *p, uint32_t generation) {
  uint4 data, tags;
  ld_ll4_sys(p, data, tags);
  wait_ll4_sys(data, tags, p, generation);
}
__device__ __forceinline__ bool ll_ready(uint4 const &v, uint32_t generation) {
  uint32_t const tag = ll_tag(generation);
  return (v.y == tag) & (v.w == tag);
}
// Re-read a vector until both of its words carry the generation, backing off between reads: pollers
// share L2 slices with the writers they wait for, so only a few sample pollers spin before the bulk
// reads.
__device__ __forceinline__ void wait_ll_gpu(uint4 &v, void const *p, uint32_t generation) {
  while (!ll_ready(v, generation)) {
    __nanosleep(32);
    v = ld_ll_gpu(p);
  }
}
__device__ __forceinline__ void wait_ll_sys(uint4 &v, void const *p, uint32_t generation) {
  while (!ll_ready(v, generation)) {
    __nanosleep(32);
    v = ld_ll_sys(p);
  }
}
__device__ __forceinline__ void poll_ll_gpu(void const *p, uint32_t generation) {
  uint4 v = ld_ll_gpu(p);
  wait_ll_gpu(v, p, generation);
}
__device__ __forceinline__ void poll_ll_sys(void const *p, uint32_t generation) {
  uint4 v = ld_ll_sys(p);
  wait_ll_sys(v, p, generation);
}

// Read N LL vectors until every word carries the generation: every read of a round is in flight
// together, rounds back to back (a late word costs one round trip, not one per vector).
template <int N, class Source>
__device__ __forceinline__ void gather_ll4_gpu(uint4 (&data)[N], Source source,
                                               uint32_t generation) {
  uint4 tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_gpu(source(r), data[r], tags[r]);
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll4_ready(tags[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_gpu(source(r), data[r], tags[r]);
  }
}
template <int N, class Source>
__device__ __forceinline__ void gather_ll4_sys(uint4 (&data)[N], Source source,
                                               uint32_t generation) {
  uint4 tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll4_ready(tags[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
// Gate pollers (a few lanes per CTA) re-read without back-off.
template <int N, class Source>
__device__ __forceinline__ void gate_ll4_gpu(Source source, uint32_t generation) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_gpu(source(r), data[r], tags[r]);
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll4_ready(tags[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_gpu(source(r), data[r], tags[r]);
  }
}
// Quorum gate: the lanes sample N vectors each and return once at least `needed` of the warp's
// samples are ready (the readers then poll their own vectors directly, overlapping the stragglers'
// arrival).
template <int N, class Source>
__device__ __forceinline__ void quorum_ll4_gpu(Source source, uint32_t generation, int needed) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_gpu(source(r), data[r], tags[r]);
  for (;;) {
    int count = 0;
#pragma unroll
    for (int r = 0; r < N; ++r)
      count += __popc(__ballot_sync(0xffffffffu, ll4_ready(tags[r], generation)));
    if (count >= needed)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_gpu(source(r), data[r], tags[r]);
  }
}
// Intermediate words: {four E4M3 codes, the group's UE8M0 scale code in bits 24..31 of the tag
// half, a 24-bit call tag below it}. The 24-bit tag keeps bit 23 set, so it never equals the zeroed
// arena's 0 for any generation, and its low 23 bits are the generation's: 2^32 is a multiple of
// 2^23, so consecutive generations (the only stale state a reader can see: the record is rewritten
// every call) always differ, wrap included.
__device__ __forceinline__ uint32_t mid_tag(uint32_t generation) {
  return (generation & 0x7fffffu) | 0x800000u;
}
__device__ __forceinline__ void st_mid_gpu(void *p, uint32_t codes, uint32_t scale,
                                           uint32_t generation) {
  uint64_t const w = uint64_t(codes) | (uint64_t((scale << 24) | mid_tag(generation)) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ bool mid4_ready(uint4 const &tags, uint32_t generation) {
  uint32_t const tag = mid_tag(generation);
  return ((tags.x & 0xffffffu) == tag) & ((tags.y & 0xffffffu) == tag) &
         ((tags.z & 0xffffffu) == tag) & ((tags.w & 0xffffffu) == tag);
}
// A round's tag test is an OR of XOR differences (zero iff all four 24-bit tags match); the empty
// asm keeps each vector's difference opaque, so the compiler builds a shallow tree of three-input
// logic ops instead of a serially dependent predicate chain (a polling round sits on the critical
// path of its hand-off).
__device__ __forceinline__ uint32_t mid4_diff(uint4 const &tags, uint32_t tag) {
  uint32_t d = (((tags.x ^ tag) | (tags.y ^ tag)) | ((tags.z ^ tag) | (tags.w ^ tag))) & 0xffffffu;
  asm("" : "+r"(d));
  return d;
}
template <int N> __device__ __forceinline__ uint32_t or_tree(uint32_t const (&v)[N]) {
  uint32_t acc[3] = {0u, 0u, 0u};
#pragma unroll
  for (int i = 0; i < N; ++i)
    acc[i % 3] |= v[i];
  return acc[0] | acc[1] | acc[2];
}
template <int N, class Source>
__device__ __forceinline__ void gather_mid_gpu(uint4 (&data)[N], uint4 (&tags)[N], Source source,
                                               uint32_t generation) {
  uint32_t const tag = mid_tag(generation);
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_gpu(source(r), data[r], tags[r]);
  for (;;) {
    uint32_t diff[N];
#pragma unroll
    for (int r = 0; r < N; ++r)
      diff[r] = mid4_diff(tags[r], tag);
    if (or_tree(diff) == 0)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (diff[r] != 0)
        ld_ll4_gpu(source(r), data[r], tags[r]);
  }
}
// Peer-input words over NVLink: the same {four codes, scale code in bits 24..31, 24-bit tag}
// format, system scope. The input buffers alternate by generation parity, so a reader's stale state
// is generation g - 2, which the 23 low tag bits always tell apart (wrap included, as above); the
// tag never equals the zeroed arena's 0.
__device__ __forceinline__ void st_tag24_sys(void *p, uint32_t codes, uint32_t scale,
                                             uint32_t generation) {
  uint64_t const w = uint64_t(codes) | (uint64_t((scale << 24) | mid_tag(generation)) << 32);
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(w) : "memory");
}
template <int N, class Source>
__device__ __forceinline__ void quorum_tag24_sys(Source source, uint32_t generation, int quorum) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    int count = 0;
#pragma unroll
    for (int r = 0; r < N; ++r)
      count += mid4_ready(tags[r], generation) ? 1 : 0;
    if (int(__reduce_add_sync(0xffffffffu, uint32_t(count))) >= quorum)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!mid4_ready(tags[r], generation))
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
// Non-blocking test of an mbarrier phase (acquire).
__device__ __forceinline__ bool test_bar(uint32_t p, uint32_t phase) {
  uint32_t done;
  asm volatile("{ .reg .pred d; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 d,[%1],%2; "
               "selp.u32 %0,1,0,d; }"
               : "=r"(done)
               : "r"(p), "r"(phase)
               : "memory");
  return done != 0;
}
// The same gate, also released (warp-uniformly) once the mbarrier `landed` completed its first
// phase.
template <int N, class Source>
__device__ __forceinline__ void quorum_tag24_sys_or(Source source, uint32_t generation, int quorum,
                                                    uint32_t landed) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    int count = 0;
#pragma unroll
    for (int r = 0; r < N; ++r)
      count += mid4_ready(tags[r], generation) ? 1 : 0;
    if (int(__reduce_add_sync(0xffffffffu, uint32_t(count))) >= quorum)
      return;
    if (__any_sync(0xffffffffu, test_bar(landed, 0)))
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!mid4_ready(tags[r], generation))
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
template <int N, class Source>
__device__ __forceinline__ void gather_tag24_sys(uint4 (&data)[N], uint4 (&tags)[N], Source source,
                                                 uint32_t generation) {
  uint32_t const tag = mid_tag(generation);
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    uint32_t diff[N];
#pragma unroll
    for (int r = 0; r < N; ++r)
      diff[r] = mid4_diff(tags[r], tag);
    if (or_tree(diff) == 0)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (diff[r] != 0)
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
// One 16-byte sample of peer-input words (two tags), polled with back-off.
__device__ __forceinline__ void poll_tag24_sys(void const *p, uint32_t generation) {
  uint32_t const tag = mid_tag(generation);
  uint4 v = ld_ll_sys(p);
  while (((v.y & 0xffffffu) != tag) | ((v.w & 0xffffffu) != tag)) {
    __nanosleep(32);
    v = ld_ll_sys(p);
  }
}
// The same with one sample per active lane.
template <class Source>
__device__ __forceinline__ void quorum1_ll4_gpu(Source source, uint32_t generation, int needed,
                                                bool active) {
  uint4 data = make_uint4(0, 0, 0, 0), tags = make_uint4(0, 0, 0, 0);
  if (active)
    ld_ll4_gpu(source(), data, tags);
  for (;;) {
    bool const ready = active && ll4_ready(tags, generation);
    if (__popc(__ballot_sync(0xffffffffu, ready)) >= needed)
      return;
    if (active && !ready)
      ld_ll4_gpu(source(), data, tags);
  }
}
// Gate pollers released once at least `quorum` of the warp's 32 N samples carry the generation (the
// stragglers are read directly by the bulk gather that follows).
template <int N, class Source>
__device__ __forceinline__ void quorum_ll4_sys(Source source, uint32_t generation, int quorum) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    int count = 0;
#pragma unroll
    for (int r = 0; r < N; ++r)
      count += ll4_ready(tags[r], generation) ? 1 : 0;
    if (int(__reduce_add_sync(0xffffffffu, uint32_t(count))) >= quorum)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
template <int N, class Source>
__device__ __forceinline__ void gate_ll4_sys(Source source, uint32_t generation) {
  uint4 data[N], tags[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    ld_ll4_sys(source(r), data[r], tags[r]);
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll4_ready(tags[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll4_ready(tags[r], generation))
        ld_ll4_sys(source(r), data[r], tags[r]);
  }
}
template <int N, class Source>
__device__ __forceinline__ void gate_ll_gpu(Source source, uint32_t generation) {
  uint4 v[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    v[r] = ld_ll_gpu(source(r));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll_ready(v[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll_ready(v[r], generation))
        v[r] = ld_ll_gpu(source(r));
  }
}
template <int N, class Source>
__device__ __forceinline__ void gate_ll_sys(Source source, uint32_t generation) {
  uint4 v[N];
#pragma unroll
  for (int r = 0; r < N; ++r)
    v[r] = ld_ll_sys(source(r));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll_ready(v[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll_ready(v[r], generation))
        v[r] = ld_ll_sys(source(r));
  }
}
// The same for single 8-byte words {data, generation}.
__device__ __forceinline__ uint64_t ld_ll1_gpu(void const *p) {
  uint64_t w;
  asm volatile("ld.relaxed.gpu.global.b64 %0,[%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}
template <int N, class Source>
__device__ __forceinline__ void gather_ll1_gpu(uint64_t (&w)[N], Source source,
                                               uint32_t generation) {
#pragma unroll
  for (int r = 0; r < N; ++r)
    w[r] = ld_ll1_gpu(source(r));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= uint32_t(w[r] >> 32) == ll_tag(generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (uint32_t(w[r] >> 32) != ll_tag(generation))
        w[r] = ld_ll1_gpu(source(r));
  }
}
// The same for 16-byte vectors {data 0, generation 0, data 1, generation 1}.
template <int N, class Source>
__device__ __forceinline__ void gather_ll_gpu(uint4 (&v)[N], Source source, uint32_t generation) {
#pragma unroll
  for (int r = 0; r < N; ++r)
    v[r] = ld_ll_gpu(source(r));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll_ready(v[r], generation);
    if (ready)
      return;
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll_ready(v[r], generation))
        v[r] = ld_ll_gpu(source(r));
  }
}
template <int N, class Source>
__device__ __forceinline__ void gather_ll_sys(uint4 (&v)[N], Source source, uint32_t generation) {
#pragma unroll
  for (int r = 0; r < N; ++r)
    v[r] = ld_ll_sys(source(r));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int r = 0; r < N; ++r)
      ready &= ll_ready(v[r], generation);
    if (ready)
      return;
    __nanosleep(32);
#pragma unroll
    for (int r = 0; r < N; ++r)
      if (!ll_ready(v[r], generation))
        v[r] = ld_ll_sys(source(r));
  }
}

// Combine words: {three BF16 values, 16-bit generation}; the same single-copy atomic 64-bit
// accesses.
__device__ __forceinline__ void st_w2_sys(void *p, uint64_t w0, uint64_t w1) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0],{%1,%2};" ::"l"(p), "l"(w0), "l"(w1) : "memory");
}
__device__ __forceinline__ void st_w1_sys(void *p, uint64_t w) {
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ void ld_w2_sys(void const *p, uint64_t &w0, uint64_t &w1) {
  asm volatile("ld.relaxed.sys.global.v2.b64 {%0,%1},[%2];"
               : "=l"(w0), "=l"(w1)
               : "l"(p)
               : "memory");
}
__device__ __forceinline__ uint64_t ld_w1_sys(void const *p) {
  uint64_t w;
  asm volatile("ld.relaxed.sys.global.b64 %0,[%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}
// Combine chunks are self-validating words: the bitwise complement of four BF16 partials whose NaN
// lanes are first canonicalized to 0x7fff, so no word ever carries four 0xffff lanes and no
// complement is ever 0, the zeroed state. Every word is written once per use of its parity buffer,
// read by exactly one thread of the receiving rank and stored back to 0 by that thread in the same
// call (the next writer of that buffer, two calls later, is causally after this call's end on the
// receiving rank: it needs the receiver's combine contributions of the call between).
__device__ __forceinline__ uint32_t canonical_nan2(uint32_t x) {
  uint32_t const nan = __vcmpgtu2(x & 0x7fff7fffu, 0x7f807f80u); // 0xffff in every NaN lane
  return (x & ~nan) | (0x7fff7fffu & nan);
}
__device__ __forceinline__ uint64_t combine_word(uint32_t lo, uint32_t hi) {
  return ~(uint64_t(canonical_nan2(lo)) | (uint64_t(canonical_nan2(hi)) << 32));
}
// Read a chunk word from each of the WORLD senders until none is 0; every read of a round is in
// flight together, rounds back to back.
template <class Chunk>
__device__ __forceinline__ void gather_c_sys(uint64_t (&w)[WORLD], Chunk chunk) {
#pragma unroll
  for (int q = 0; q < WORLD; ++q)
    w[q] = ld_w1_sys(chunk(q));
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      ready &= w[q] != 0;
    if (ready)
      return;
#pragma unroll
    for (int q = 0; q < WORLD; ++q)
      if (w[q] == 0)
        w[q] = ld_w1_sys(chunk(q));
  }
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
__device__ __forceinline__ void tma_load_3d(void *dst, CUtensorMap const *map, int c0, int c1,
                                            int c2, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0],[%1,{%2,%3,%4}],[%5];" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(barrier)
               : "memory");
}
__device__ __forceinline__ void tma_load_4d_ef(void *dst, CUtensorMap const *map, int c0, int c1,
                                               int c2, int c3, uint32_t barrier) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes."
               "L2::cache_hint [%0],[%1,{%2,%3,%4,%5}],[%6],%7;" ::"r"(smem_address(dst)),
               "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(barrier), "l"(evict_first_policy())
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
// K-major E4M3 rows with 128-byte swizzle, identically for A and B; consecutive eight-row atoms
// `stride` bytes apart.
__device__ __forceinline__ uint64_t value_desc(void const *p, uint32_t stride = 8 * 128) {
  return desc_encode(smem_address(p)) | (desc_encode(16) << 16) | (desc_encode(stride) << 32) |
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
// M128 x N16 x K32, FP32 accumulator in TMEM.
__device__ __forceinline__ void mma_mxf8(uint32_t accumulator, uint64_t a_desc, uint64_t b_desc,
                                         uint32_t sfa, uint32_t sfb, bool accumulate,
                                         uint32_t scale_byte) {
  constexpr uint32_t kDescriptor = (2u << 17) | (1u << 23) | (1u << 27);
  uint32_t const descriptor = kDescriptor | (scale_byte << 29) | (scale_byte << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], %1, %2, %3, [%4], [%5], p; }" ::"r"(accumulator),
               "l"(a_desc), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}
// The same with the A operand (M128 x K32 E4M3, one row per lane in eight columns) in tensor
// memory.
__device__ __forceinline__ void mma_mxf8_ta(uint32_t accumulator, uint32_t a_tmem, uint64_t b_desc,
                                            uint32_t sfa, uint32_t sfb, bool accumulate,
                                            uint32_t scale_byte) {
  constexpr uint32_t kDescriptor = (2u << 17) | (1u << 23) | (1u << 27);
  uint32_t const descriptor = kDescriptor | (scale_byte << 29) | (scale_byte << 4);
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0; "
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
               "[%0], [%1], %2, %3, [%4], [%5], p; }" ::"r"(accumulator),
               "r"(a_tmem), "l"(b_desc), "r"(descriptor), "r"(sfa), "r"(sfb), "r"(int(accumulate))
               : "memory");
}
// 128 rows x 32 bytes (one K32 block of a K-major SW128 page) from shared memory into eight TMEM
// columns.
__device__ __forceinline__ void copy_rows(uint32_t destination, uint64_t descriptor) {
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
// 32 consecutive TMEM columns of the warp's 32 lanes (one register per column).
__device__ __forceinline__ void store_tmem32(uint32_t address, uint32_t const (&v)[32]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%"
               "23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]),
               "r"(v[7]), "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]),
               "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]),
               "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
               "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
               : "memory");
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
  gate = fminf(m3::bf16_round(gate), 7.f);
  up = fminf(fmaxf(m3::bf16_round(up), -7.f), 7.f);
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
__device__ __forceinline__ uint32_t e4m3x2(float hi, float lo) {
  uint16_t v;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(v) : "f"(hi), "f"(lo));
  return v;
}
// The same quantization for a 32-value group held four values per lane by eight consecutive lanes
// (8 k .. 8 k + 7) of a full warp; returns the four codes, the first value's in the low byte.
__device__ __forceinline__ uint32_t quantize4(float const (&x)[4], uint8_t &scale) {
  int ordered = -1;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int const magnitude = __float_as_int(fabsf(x[i]));
    ordered = max(ordered, magnitude > 0x7f800000 ? -1 : magnitude);
  }
#pragma unroll
  for (int d = 1; d < 8; d <<= 1)
    ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, d));
  scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
  float const inverse = m3::input_inv_scale(scale);
  return e4m3x2(x[1] * inverse, x[0] * inverse) | (e4m3x2(x[3] * inverse, x[2] * inverse) << 16);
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
} // namespace mega_dense_mlp_b2::kernels
