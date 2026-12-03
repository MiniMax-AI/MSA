// Lossless BF16 all-gather records. Every invocation writes and consumes every slot.
#pragma once
#include "m3_sync.cuh"

namespace m3 {
namespace dense {

constexpr int kAgOctetElems = 8;
constexpr int kAgOctetRecords = kOwnerRows / kAgOctetElems;  // 56
constexpr size_t kAgHiddenBytes = size_t(kAgOctetRecords) * 16;
constexpr size_t kAgOctetPayloadBytes = kAgHiddenBytes * 2; // hidden and the rounded layer output
constexpr size_t kAgOctetSlotBytes = 2048;                 // a 128-B-aligned owner/token home
static_assert(kOwnerRows % kAgOctetElems == 0 && kAgOctetRecords <= 64, "two sign bitmaps cover the hidden row");
static_assert(kAgOctetPayloadBytes + kCprimePerOwner * 8 <= kAgOctetSlotBytes, "payload and metadata are disjoint");
static_assert((arena::kInbox2 & 127u) == 0 && (kAgOctetSlotBytes & 127u) == 0, "aligned owner/token slot homes");
static_assert(arena::kInbox2 + size_t(2) * kWorld * kQ * kAgOctetSlotBytes <= arena::kArenaBytes, "compact AG fits arena");

__host__ __device__ constexpr size_t ag_octet_slot(uint32_t epoch, int owner, int tok) {
  return arena::kInbox2 + ((size_t(epoch & 1u) * kWorld + owner) * kQ + tok) * kAgOctetSlotBytes;
}

// Both initially zero banks first receive phase 1 (epochs 1 and 2). Each bank's
// phase flips on every reuse, including uint32_t wrap. Natural epochs are required.
__device__ __forceinline__ uint32_t ag_octet_phase(uint32_t epoch) {
  return ((epoch + 1u) >> 1) & 1u;
}

__device__ __forceinline__ void ag_meta_store(void* address, uint32_t signs, uint32_t epoch) {
  const uint64_t value = uint64_t(signs) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(address), "l"(value) : "memory");
}

__device__ __forceinline__ uint64_t ag_meta_load(const void* address) {
  uint64_t value;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ void ag_octet_store(void* address, const uint4& words, uint32_t phase) {
  // Sign bit of the last BF16 is saved in metadata; every other payload bit is retained.
  st_rec(address, words.x, words.y, words.z, (words.w & 0x7fffffffu) | (phase << 31));
}

struct AgPair { uint4 hidden, output; };

__device__ __forceinline__ AgPair ag_octet_wait(const uint8_t* slot, int rec, uint32_t epoch) {
  const void* payload = slot + size_t(rec) * 16;
  const void* output = slot + kAgHiddenBytes + size_t(rec) * 16;
  const void* metadata = slot + kAgOctetPayloadBytes + size_t(rec >> 3) * 8;
  const uint32_t phase = ag_octet_phase(epoch);
  uint64_t lo, hi, olo, ohi;
  ld_rec(payload, lo, hi);
  ld_rec(output, olo, ohi);
  uint64_t meta = ag_meta_load(metadata);
  // Metadata publishes its sign bitmap only. It never stands in for payload completion.
  while (uint32_t(meta >> 32) != epoch || uint32_t(hi >> 63) != phase || uint32_t(ohi >> 63) != phase) {
    if (uint32_t(hi >> 63) != phase) ld_rec(payload, lo, hi);
    if (uint32_t(ohi >> 63) != phase) ld_rec(output, olo, ohi);
    if (uint32_t(meta >> 32) != epoch) meta = ag_meta_load(metadata);
    __nanosleep(32);
  }
  const uint32_t sign = ((uint32_t(meta) >> (rec & 7)) & 1u) << 31;
  const uint32_t osign = ((uint32_t(meta) >> (8 + (rec & 7))) & 1u) << 31;
  return AgPair{make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi),
                          (uint32_t(hi >> 32) & 0x7fffffffu) | sign),
                make_uint4(uint32_t(olo), uint32_t(olo >> 32), uint32_t(ohi),
                          (uint32_t(ohi >> 32) & 0x7fffffffu) | osign)};
}

// The same lossless tag encoding for a DOWN CTA's complete 64-column partial.
// One (source,64-column group,token) owns eight b128 payloads and one b64
// sign/epoch word. Metadata and payload completion are checked independently.
constexpr int kRsOctetsPerGroup = kDownRowsPerCta / kAgOctetElems;
constexpr int kRsOctetsPerOwner = kCprimePerOwner * kRsOctetsPerGroup;
constexpr size_t kRsOctetPayloadBytes = kRsOctetsPerGroup * 16;
constexpr size_t kRsOctetSlotBytes = kRsOctetPayloadBytes;
constexpr size_t kRsMetaBase = arena::kInbox1 + size_t(2) * kWorld * kCprimePerOwner * kQ * kRsOctetSlotBytes;
static_assert(kRsOctetsPerGroup == 8 && kRsOctetsPerOwner == kAgOctetRecords,
              "complete DOWN groups map bijectively to OWNER octets");
static_assert(kRsMetaBase + size_t(2) * kWorld * kCprimePerOwner * kQ * 8 <= arena::kInbox2,
              "compact RS and AG do not overlap");
static_assert((arena::kInbox1 & 127u) == 0 && (kRsOctetSlotBytes & 127u) == 0,
              "every RS payload group starts at a 128-byte boundary");

__host__ __device__ constexpr size_t rs_octet_slot(uint32_t epoch, int src, int cp, int tok) {
  return arena::kInbox1 + (((size_t(epoch & 1u) * kWorld + src) * kCprimePerOwner + cp) * kQ + tok) * kRsOctetSlotBytes;
}

__host__ __device__ constexpr size_t rs_octet_metadata(uint32_t epoch, int src, int cp, int tok) {
  return kRsMetaBase + (((size_t(epoch & 1u) * kWorld + src) * kCprimePerOwner + cp) * kQ + tok) * 8;
}

__device__ __forceinline__ void rs_octets_poll16(const uint8_t* slot, const uint8_t* meta_base, int rec, uint32_t epoch,
                                               uint64_t (&lo)[kWorld], uint64_t (&hi)[kWorld]) {
  constexpr size_t stride = size_t(kCprimePerOwner) * kQ * kRsOctetSlotBytes;
  constexpr size_t meta_stride = size_t(kCprimePerOwner) * kQ * 8;
  const uint32_t phase = ag_octet_phase(epoch);
  uint64_t metadata[kWorld];
#pragma unroll
  for (int src = 0; src < kWorld; ++src) {
    ld_rec(slot + src * stride + rec * 16, lo[src], hi[src]);
    metadata[src] = ag_meta_load(meta_base + src * meta_stride);
  }
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      ok &= uint32_t(hi[src] >> 63) == phase && uint32_t(metadata[src] >> 32) == epoch;
    if (ok) break;
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      if (uint32_t(hi[src] >> 63) != phase)
        ld_rec(slot + src * stride + rec * 16, lo[src], hi[src]);
      if (uint32_t(metadata[src] >> 32) != epoch)
        metadata[src] = ag_meta_load(meta_base + src * meta_stride);
    }
    __nanosleep(32);
  }
#pragma unroll
  for (int src = 0; src < kWorld; ++src)
    hi[src] = (hi[src] & 0x7fffffffffffffffull) | (uint64_t((uint32_t(metadata[src]) >> rec) & 1u) << 63);
}

}  // namespace dense
}  // namespace m3
