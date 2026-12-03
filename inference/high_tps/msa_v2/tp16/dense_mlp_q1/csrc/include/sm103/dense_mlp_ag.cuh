// Lossless BF16 all-gather records. Every invocation writes and consumes every slot.
#pragma once
#include "m3_sync.cuh"

namespace m3 {
namespace dense {

// Live-row records contain their complete BF16 pair and full epoch in the
// same naturally aligned scalar access. No separate payload is published.
constexpr int kPairRsCount = kDownRowsPerCta / 2;
constexpr int kPairAgCount = kOwnerRows / 2;
constexpr size_t kPairRsSlotBytes = size_t(kPairRsCount) * 8;
constexpr size_t kPairAgSlotBytes = size_t(kPairAgCount) * 8;
static_assert(kQ == 1 && kPairRsCount == 32 && kPairAgCount == 224,
              "tagged pairs cover exactly the public live row");
static_assert(arena::kInbox1 + size_t(2) * kWorld * kCprimePerOwner * kQ * kPairRsSlotBytes <=
                  arena::kInbox2,
              "live-row RS pair homes are disjoint from AG");
static_assert(arena::kInbox2 + size_t(2) * kWorld * kQ * kPairAgSlotBytes <= arena::kArenaBytes,
              "live-row AG pair homes fit the arena");

__device__ __forceinline__ uint64_t pair_record_load(const void *address) {
  uint64_t record;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(record) : "l"(address) : "memory");
  return record;
}

// Direct all-reduce: every rank receives each source's complete live partial.
// These banks hold the reduce-scatter and all-gather records.
constexpr size_t kArSourceBytes = size_t(kH / 2) * 8;
constexpr size_t kArBankBytes = size_t(kWorld) * kArSourceBytes;
static_assert(kArSourceBytes == 28672 && kArBankBytes == 458752 &&
                  arena::kInbox1 + 2 * kArBankBytes == 0x100000,
              "direct pair homes occupy [0x20000,0x100000), disjoint from activation records");
static_assert(arena::kInbox1 + 2 * kArBankBytes <= arena::kArenaBytes,
              "two complete-partial pair banks fit the current state's arena");
__host__ __device__ constexpr size_t ar_pair_slot(uint32_t epoch, int src, int item) {
  return arena::kInbox1 + size_t(epoch & 1u) * kArBankBytes + size_t(src) * kArSourceBytes +
         size_t(item) * kPairRsSlotBytes;
}
__device__ __forceinline__ uint32_t epoch_pair_difference(uint32_t a, uint32_t b, uint32_t epoch) {
  uint32_t mismatch;
  // Per bit: (a XOR epoch) OR (b XOR epoch). Zero iff both full tags match.
  asm("lop3.b32 %0, %1, %2, %3, 0x7e;" : "=r"(mismatch) : "r"(a), "r"(b), "r"(epoch));
  return mismatch;
}

// A dedicated receiver lane owns one output pair and validates all sources.
// Its local source is only a polling gate; all16 full epochs are still checked.
__device__ __forceinline__ void ar_pairs_poll16(const uint8_t *slot, int pair, uint32_t epoch,
                                                uint64_t (&records)[kWorld]) {
#pragma unroll
  for (int src = 0; src < kWorld; ++src)
    records[src] = pair_record_load(slot + size_t(src) * kArSourceBytes + size_t(pair) * 8);
  for (;;) {
    uint32_t pending = 0u;
#pragma unroll
    for (int i = 0; i < kWorld / 2; ++i)
      pending |= epoch_pair_difference(uint32_t(records[2 * i] >> 32),
                                       uint32_t(records[2 * i + 1] >> 32), epoch);
    if (__all_sync(0xffffffffu, pending == 0u))
      break;
#pragma unroll
    for (int src = 0; src < kWorld; ++src)
      if (uint32_t(records[src] >> 32) != epoch)
        records[src] = pair_record_load(slot + size_t(src) * kArSourceBytes + size_t(pair) * 8);
    __nanosleep(32);
  }
}
__device__ __forceinline__ uint32_t ag_pair_wait(const void *address, uint32_t epoch) {
  uint64_t record = pair_record_load(address);
  while (uint32_t(record >> 32) != epoch) {
    __nanosleep(32);
    record = pair_record_load(address);
  }
  return uint32_t(record);
}

// Octet record geometry of the reduce-scatter and all-gather arena regions.

constexpr int kAgOctetElems = 8;
constexpr int kAgOctetRecords = kOwnerRows / kAgOctetElems; // 56
constexpr size_t kAgHiddenBytes = size_t(kAgOctetRecords) * 16;
constexpr size_t kAgOctetPayloadBytes =
    kAgHiddenBytes; // hidden only; receivers compute the exact layer output locally
constexpr size_t kAgOctetSlotBytes =
    1024; // one aligned hidden row plus independent sign/epoch words
static_assert(kOwnerRows % kAgOctetElems == 0 && kAgOctetRecords <= 64,
              "two sign bitmaps cover the hidden row");
static_assert(kAgOctetPayloadBytes + kCprimePerOwner * 8 <= kAgOctetSlotBytes,
              "payload and metadata are disjoint");
static_assert((arena::kInbox2 & 127u) == 0 && (kAgOctetSlotBytes & 127u) == 0,
              "aligned owner/token slot homes");
static_assert(arena::kInbox2 + size_t(2) * kWorld * kQCap * kAgOctetSlotBytes <= arena::kArenaBytes,
              "compact AG fits arena");


// The same lossless tag encoding for a DOWN CTA's complete 64-column partial.
// One (source,64-column group,token) owns eight b128 payloads and one b64
// sign/epoch word. Metadata and payload completion are checked independently.
constexpr int kRsOctetsPerGroup = kDownRowsPerCta / kAgOctetElems;
constexpr int kRsOctetsPerOwner = kCprimePerOwner * kRsOctetsPerGroup;
constexpr size_t kRsOctetPayloadBytes = kRsOctetsPerGroup * 16;
constexpr size_t kRsOctetSlotBytes = kRsOctetPayloadBytes;
constexpr size_t kRsMetaBase =
    arena::kInbox1 + size_t(2) * kWorld * kCprimePerOwner * kQCap * kRsOctetSlotBytes;
static_assert(kRsOctetsPerGroup == 8 && kRsOctetsPerOwner == kAgOctetRecords,
              "complete DOWN groups map bijectively to OWNER octets");
static_assert(kRsMetaBase + size_t(2) * kWorld * kCprimePerOwner * kQCap * 8 <= arena::kInbox2,
              "compact RS and AG do not overlap");
static_assert((arena::kInbox1 & 127u) == 0 && (kRsOctetSlotBytes & 127u) == 0,
              "every RS payload group starts at a 128-byte boundary");


} // namespace dense
} // namespace m3
