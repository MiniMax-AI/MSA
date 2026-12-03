#pragma once
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"

namespace m3idx {
namespace coll {

__device__ __forceinline__ void arena_warm(const uint8_t *arena, int part) {
  constexpr uint32_t kBank = uint32_t(16 * 7 * kQ * kAttnRsRecPerTok * 16);
  static_assert(kBank % 16u == 0u && (kGrid * 4) % 16 == 0 &&
                    (oproj_groups(kMaxHeads) * kQ * 2) % 16 == 0 &&
                    arena::kInbox1 + 2 * size_t(kBank) <= arena::kInbox2 &&
                    arena::kCounters + size_t(kCntCount) * arena::kCounterLine <= arena::kEpochAttn,
                "16-B multiple prefetch sizes inside their arena regions");
  static_assert(arena::kQ8 + size_t(kQ) * 4096 <= arena::kLLInbox && arena::kXqPkPage % 16 == 0 &&
                    arena::kXqAttnPk + size_t(kProjPages) * arena::kXqPkPage <= arena::kKvPad,
                "Q8 and packed xq images");
  if (part == 0) {
    prefetch_l2_bulk(arena + arena::kCounters, uint32_t(kCntCount) * uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + arena::kEpochAttn, uint32_t(kGrid) * 4u);
  } else if (part == 1) {
    prefetch_l2_bulk(arena + arena::kORec, arena::kORecBytes);
  } else if (part == 8 || part == 9) {
    // PROJ -> QKFIN split-K partial records (cold since the previous call): one half per part, so
    // QKFIN's polls hit L2.
    constexpr uint32_t kQkPartHalf = uint32_t(kMaxHeads + 1) * 3u * kQ * 256u * 8u / 2u;
    static_assert(kQkPartHalf % 16u == 0u &&
                      arena::kQkPart + 2 * size_t(kQkPartHalf) <= arena::kAttnStats,
                  "QK partial-record halves");
    prefetch_l2_bulk(arena + arena::kQkPart + size_t(part - 8) * kQkPartHalf, kQkPartHalf);
    if (part == 8) {
      prefetch_l2_bulk(arena + arena::kXqAttnPk, uint32_t(kProjPages) * arena::kXqPkPage);
    } else {
      prefetch_l2_bulk(arena + arena::kQ8, uint32_t(kQ) * 4096u);
      prefetch_l2_bulk(arena + arena::kKvPad, uint32_t(kBlockTokens - 1) * uint32_t(kD));
      prefetch_l2_bulk(arena + arena::kQkRec, uint32_t(kQ * (kMaxHeads + 1) * 32 * 16));
    }
  } else if (part == 2 || part == 3) {
    prefetch_l2_bulk(arena + arena::kInbox1 + size_t(part - 2) * kBank, kBank);
  } else if (part == 4 || part == 5) {
    constexpr uint32_t kBank2 = uint32_t(16 * kQ * kAgRecPerTok * 16);
    static_assert(kBank2 % 16u == 0u && arena::kInbox2 + 2 * size_t(kBank2) <= arena::kRouterPart,
                  "all-gather banks inside inbox2");
    prefetch_l2_bulk(arena + arena::kInbox2 + size_t(part - 4) * kBank2, kBank2);
  } else if (part == 6 || part == 7) {
    constexpr uint32_t kQuarter = uint32_t(kQ * 16 * kMaxHeads * arena::kAttnRecPerHead * 16 / 4);
    static_assert(kQuarter % 16u == 0u, "attention split-record quarters");
    prefetch_l2_bulk(arena + arena::kAttnRec + size_t(part - 6) * 2 * kQuarter, kQuarter);
    prefetch_l2_bulk(arena + arena::kAttnRec + size_t(part - 6) * 2 * kQuarter + kQuarter,
                     kQuarter);
  }
}

__device__ __forceinline__ void ag_publish_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok, int group, const uint16_t *stream,
                                                 int i) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = remote == kWorld - 1
                       ? rank
                       : remote + int(remote >= rank); // kWorld - 1: own slot (MoE heads)
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec(peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0],
         w[1], w[2], epoch);
}

constexpr int kAgPublishWarps = 12;
static_assert(kAgRecPerGroup == 6 && 2 * kAgPublishWarps >= kWorld && kAgPublishWarps <= kWorld - 1,
              "two slots (peers or the own slot) per publisher warp");
__device__ __forceinline__ void ag_publish_slot(uint8_t *const *peers, int rank, uint32_t epoch,
                                                int tok, int group, const uint16_t *stream,
                                                int wslot, int lane) {
  const int remote = wslot + kAgPublishWarps * (lane / kAgRecPerGroup),
            part = lane % kAgRecPerGroup;
  if (lane < 2 * kAgRecPerGroup && remote < kWorld)
    ag_publish_group(peers, rank, epoch, tok, group, stream, remote * kAgRecPerGroup + part);
}

constexpr uint32_t kOwnerPrefetchOff = 72u * 1024u;
constexpr int kOwnerPrefetchRecords = 6;

constexpr uint32_t kOwnerStageSourceBytes = kOwnerPrefetchRecords * 16u;
constexpr uint32_t kOwnerStageBytes = (kWorld - 1) * kOwnerStageSourceBytes;

constexpr uint32_t kOwnerStreamOff = kOwnerPrefetchOff + kOwnerStageBytes;
static_assert(kOwnerStreamOff + kAgGroupStreamBytes <= kOpScratchBytes,
              "owner record prefetch + producer group stream fit below the page ring");

constexpr uint32_t kIdxOwnerPrefetchOff = 86u * 1024u;
constexpr uint32_t kIdxOwnerStreamOff = kIdxOwnerPrefetchOff + kOwnerStageBytes;
static_assert(kIdxOwnerStreamOff + kAgGroupStreamBytes <= kOpScratchBytes,
              "rank-0 owner record prefetch + stream fit below the page ring");

constexpr uint32_t kIdxOwnerSlabBytes =
    (kOwnerStageBytes + uint32_t(kAgGroupStreamBytes) + 15u) & ~15u;
static_assert(kOwnerStageBytes % 16u == 0u && kIdxOwnerSlabBytes <= 2048u,
              "16-B staged records, small slab");

constexpr uint32_t kIdxOwnerMultiPrefetchOff = 0u;
constexpr uint32_t kIdxOwnerMultiStreamOff = kIdxOwnerMultiPrefetchOff + kOwnerStageBytes;
static_assert(kIdxOwnerMultiStreamOff + kAgGroupStreamBytes <= 2048,
              "multi-wave rank-0 owner slab (72 B bf16 stream) stays below the indexer's "
              "kTmemAddrOff (idx_ops.cuh)");

__device__ __forceinline__ void owner_stage_record(uint32_t stage_s, int rec, int src, uint64_t lo,
                                                   uint64_t hi) {
  const uint32_t off = uint32_t(src) * kOwnerStageSourceBytes + uint32_t(rec) * 16u;
  sts_128(stage_s + off,
          make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32)));
}

__device__ __forceinline__ void owner_group_prefetch(uint8_t *arena, uint32_t epoch, int tok,
                                                     int group, int H, uint8_t *scratch, int ptid) {
  (void)H;
  const int cprime = group >> 1;
  const int row0 = (group & 1) * 32;
  const int first_rec = row0 / kAttnRsRecElems;
  constexpr int nrec = kOwnerPrefetchRecords;
  const int pwarp = ptid >> 5, lane = ptid & 31;
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  constexpr int kSourcesPerWarp = 4;
  const int source_in_warp = lane / nrec;
  const int poll_rec = lane - source_in_warp * nrec;
  const int src = 1 + pwarp * kSourcesPerWarp + source_in_warp;
  const bool valid = lane < kSourcesPerWarp * nrec && src < kWorld;
  uint64_t lo = 0, hi = 0;
  bool pending = false;
  if (valid) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    pending = uint32_t(hi >> 32) != epoch;
    if (!pending)
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
  }
  while (pending) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    if (uint32_t(hi >> 32) == epoch) {
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
      pending = false;
    }
  }
}

__device__ __forceinline__ void owner_group_producer(uint8_t *const *peers, int rank,
                                                     uint32_t epoch, int tok, int group, int H,
                                                     __nv_bfloat16 *attn_out, uint8_t *scratch,
                                                     int ptid) {
  owner_group_prefetch(peers[rank], epoch, tok, group, H, scratch, ptid);
  producer_sync();
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  uint16_t *stream = reinterpret_cast<uint16_t *>(scratch + kOwnerStreamOff);
  if (ptid < 32) {
    const int lane = ptid;
    const int row0 = (group & 1) * 32;
    const int first_rec = row0 / kAttnRsRecElems;

    const int elem = row0 + lane;
    const int rec_local = elem / kAttnRsRecElems - first_rec;
    const int j = elem - (elem / kAttnRsRecElems) * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(rec_local * 16 + (j >> 1) * 4);
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld - 1; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerStageSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);
    stream[lane] = b;
    if (lane < 4)
      stream[32 + lane] = 0;
    reinterpret_cast<uint16_t *>(
        attn_out)[size_t(tok) * kH + size_t(rank) * kOwnerRows + group * 32 + lane] = b;
  }
  named_sync(14, kBlock);
  ag_publish_slot(peers, rank, epoch, tok, group, stream, ptid >> 5, ptid & 31);
}

template <bool kSingleWave>
__device__ __forceinline__ void
owner_group_index_producer(uint8_t *const *peers, int rank, uint32_t epoch, int tok, int group,
                           __nv_bfloat16 *attn_out, uint8_t *scratch, int ptid) {
  producer_sync();
  uint8_t *arena = peers[rank];
  const int cprime = group >> 1;
  const int row0 = (group & 1) * 32;
  const int first_rec = row0 / kAttnRsRecElems;
  constexpr int nrec = kOwnerPrefetchRecords;
  const int pwarp = ptid >> 5, lane = ptid & 31;
  constexpr uint32_t kStageOff = 0u;
  constexpr uint32_t kStreamOff = kOwnerStageBytes;
  const uint32_t stage_s = smem_u32(scratch + kStageOff);
  constexpr int kSourcesPerWarp = 4;
  const int source_in_warp = lane / nrec;
  const int poll_rec = lane - source_in_warp * nrec;
  const int src = 1 + pwarp * kSourcesPerWarp + source_in_warp;
  const bool valid = lane < kSourcesPerWarp * nrec && src < kWorld;
  uint64_t lo = 0, hi = 0;
  bool pending = false;
  if (valid) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    pending = uint32_t(hi >> 32) != epoch;
    if (!pending)
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
  }
  while (pending) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    if (uint32_t(hi >> 32) == epoch) {
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
      pending = false;
    }
  }
  producer_sync();
  uint16_t *stream = reinterpret_cast<uint16_t *>(scratch + kStreamOff);
  if (ptid < 32) {
    const int elem = row0 + lane;
    const int rec = elem / kAttnRsRecElems;
    const int rec_local = rec - first_rec;
    const int j = elem - rec * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(rec_local * 16 + (j >> 1) * 4);
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld - 1; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerStageSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);
    stream[lane] = b;
    if (lane < 4)
      stream[32 + lane] = 0;
    reinterpret_cast<uint16_t *>(attn_out)[size_t(tok) * kH + group * 32 + lane] = b;
  }
  producer_sync();
  const int pub_lane = ptid & 31, pub_remote = (ptid >> 5) + 4 * (pub_lane / kAgRecPerGroup);
  if (pub_lane < 4 * kAgRecPerGroup && pub_remote < kWorld)
    ag_publish_group(peers, rank, epoch, tok, group, stream,
                     pub_remote * kAgRecPerGroup + pub_lane % kAgRecPerGroup);
}

} // namespace coll
} // namespace m3idx
