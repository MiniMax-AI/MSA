#pragma once
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"

namespace m3ia {
namespace coll {

// Predicated stores of the warm passes: the same address and data computation as the plain store,
// the store itself issued only when p holds (a pass with p false fetches the instruction stream and
// touches no global memory).
__device__ __forceinline__ void st_rec_if(bool p, void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                          uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .pred q;\n\t.reg .b128 r;\n\tsetp.ne.u32 q, %3, 0;\n\tmov.b128 r, {%1, %2};\n\t"
      "@q st.relaxed.sys.global.b128 [%0], r;\n\t}" ::"l"(a),
      "l"(lo), "l"(hi), "r"(uint32_t(p))
      : "memory");
}
__device__ __forceinline__ void st_rec_gpu_if(bool p, void *a, uint32_t w0, uint32_t w1,
                                              uint32_t w2, uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .pred q;\n\t.reg .b128 r;\n\tsetp.ne.u32 q, %3, 0;\n\tmov.b128 r, {%1, %2};\n\t"
      "@q st.relaxed.gpu.global.b128 [%0], r;\n\t}" ::"l"(a),
      "l"(lo), "l"(hi), "r"(uint32_t(p))
      : "memory");
}
__device__ __forceinline__ void st_u16_if(bool p, void *a, uint16_t v) {
  asm volatile(
      "{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %2, 0;\n\t@q st.global.u16 [%0], %1;\n\t}" ::"l"(a),
      "h"(v), "r"(uint32_t(p))
      : "memory");
}
__device__ __forceinline__ void st_u32x2_if(bool p, void *a, uint32_t v0, uint32_t v1) {
  asm volatile(
      "{\n\t.reg .pred q;\n\tsetp.ne.u32 q, %3, 0;\n\t@q st.global.v2.u32 [%0], {%1, %2};\n\t}" ::
          "l"(a),
      "r"(v0), "r"(v1), "r"(uint32_t(p))
      : "memory");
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

constexpr int kAgPublishWarps = 4;
static_assert(kAgRecPerGroup == 6 && 2 * kAgPublishWarps >= kWorld,
              "two slots (peers or the own slot) per publisher warp");

constexpr uint32_t kOwnerPrefetchOff = 72u * 1024u;
constexpr int kOwnerPrefetchRecords = 6;

constexpr uint32_t kOwnerStageSourceBytes = kOwnerPrefetchRecords * 16u;
constexpr uint32_t kOwnerStageBytes = (kWorld - 1) * kOwnerStageSourceBytes;
// DCP8 owner chunk (64 rows = two 32-row groups): 11 RS records from each of the 8 sources.
constexpr uint32_t kOwnerChunkSourceBytes = kAttnRsRecPerTok * 16u;
constexpr uint32_t kOwnerChunkStageBytes = kWorld * kOwnerChunkSourceBytes;

constexpr uint32_t kOwnerStreamOff = kOwnerPrefetchOff + kOwnerChunkStageBytes;
static_assert(kOwnerStreamOff + 2 * kAgGroupStreamBytes <= kOpScratchBytes,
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

// The all-gather record i of a group (ag_publish_group), stored only when p holds.
__device__ __forceinline__ void ag_publish_group_if(bool p, uint8_t *const *peers, int rank,
                                                    uint32_t epoch, int tok, int group,
                                                    const uint16_t *stream, int i) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = remote == kWorld - 1
                       ? rank
                       : remote + int(remote >= rank); // kWorld - 1: own slot (MoE heads)
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec_if(p, peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part),
            w[0], w[1], w[2], epoch);
}

// DCP8 OWNER pair: two (token, 64-row chunk) tasks of the OWNER on the 128 producer threads of one
// CTA, so that the OWNER needs only half of the OPROJ CTAs (the body: CTAs 0 .. owner_pair_ctas -
// 1) and the other OPROJ CTAs exit as soon as their RS records are stored, handing their SMs to the
// next kernel's CTAs (which land in block order on the SMs this grid releases) one RS hop + OWNER
// earlier. Task 0 = (tok0, cp0), task 1 = (tok1, cp1) when has1. Per task: the 11 RS records of
// each of the 8 sources staged, the FP32 sum of the 8 sources in rank order from 0.f (__fadd_rn),
// one BF16 rounding = the attn_out slice and the two 32-row groups' all-gather records to the 8
// ranks (own slot = remote kWorld - 1).
// Threads: ptid < 88 = (source, record) poll that record of both tasks (the two loads in flight
// together); all 128 threads = (task, row) sum one row; ptid < 96 = (group, record i) publish
// record i of both tasks. Both tasks run in the same instructions (other addresses), so the dry
// pass (one load of each record and no re-poll, every global store predicated off) warms all of it,
// the poll loop included. Smem: per task a 1056-B stage (the records' 12 payload bytes; the epoch
// word is not staged) and a 144-B group stream, at kOwnerPairOff = the top 2400 B of the dynamic
// smem, above the resident OPROJ pages and fold that the consumers still use while the dry pass
// runs (static_assert next to the fold, ia_attn_dcp8.cuh).
constexpr uint32_t kOwnerPairRecBytes = 12u;
constexpr uint32_t kOwnerPairSourceBytes = uint32_t(kAttnRsRecPerTok) * kOwnerPairRecBytes;
constexpr uint32_t kOwnerPairStageBytes = uint32_t(kWorld) * kOwnerPairSourceBytes;
constexpr uint32_t kOwnerPairStreamBytes = 2u * uint32_t(kAgGroupStreamBytes);
constexpr uint32_t kOwnerPairOff =
    (kDynamicSmemBytes - 2u * (kOwnerPairStageBytes + kOwnerPairStreamBytes)) & ~15u;
constexpr uint32_t kOwnerPairStreamOff = kOwnerPairOff + 2u * kOwnerPairStageBytes;
static_assert(
    kOwnerPairStreamOff % 4u == 0u && kOwnerPairSourceBytes % 4u == 0u &&
        kOwnerPairStreamOff + 2u * kOwnerPairStreamBytes <= kDynamicSmemBytes,
    "the two tasks' stages and group streams fit the top of the dynamic smem (4-B aligned words)");
static_assert(kProducerThreads == 128 && kWorld * kAttnRsRecPerTok <= kProducerThreads &&
                  2 * kWorld * kAgRecPerGroup <= kProducerThreads && 2 * 64 == kProducerThreads,
              "producer threads: one (source, record) of both tasks, one (task, row), one (group, "
              "record) of both");
__device__ __forceinline__ void owner_chunk_pair_producer(uint8_t *const *peers, int rank,
                                                          uint32_t epoch, int tok0, int cp0,
                                                          int tok1, int cp1, bool has1,
                                                          __nv_bfloat16 *attn_out, uint8_t *scratch,
                                                          int ptid, bool dry = false) {
  uint8_t *arena = peers[rank];
  const uint32_t stage_s = smem_u32(scratch + kOwnerPairOff);
  if (ptid < kWorld * kAttnRsRecPerTok) {
    const int src = ptid / kAttnRsRecPerTok, rec = ptid - src * kAttnRsRecPerTok;
    const uint8_t *p0 = arena + arena::inbox1_off(epoch, src, cp0, tok0, rec);
    const uint8_t *p1 = arena + arena::inbox1_off(epoch, src, cp1, tok1, rec);
    // One poll loop for both passes: the first iteration loads both records (and only it runs in
    // the dry pass, whose loads read whatever the inbox holds and are never used for an output), so
    // the real pass finds the poll instructions fetched as well; the real pass then re-polls the
    // records still behind until they carry the epoch.
    uint64_t lo0 = 0u, hi0 = 0u, lo1 = 0u, hi1 = 0u;
    bool w0 = true, w1 = has1;
    do {
      if (src == 0) {
        lo0 = lo1 = 0u;
        hi0 = hi1 = uint64_t(epoch) << 32;
      } else {
        if (w0)
          ld_rec(p0, lo0, hi0);
        if (w1)
          ld_rec(p1, lo1, hi1);
      }
      w0 = !dry && uint32_t(hi0 >> 32) != epoch;
      w1 = !dry && has1 && uint32_t(hi1 >> 32) != epoch;
    } while (w0 || w1);
    const uint32_t off =
        stage_s + uint32_t(src) * kOwnerPairSourceBytes + uint32_t(rec) * kOwnerPairRecBytes;
    sts_u32(off, uint32_t(lo0));
    sts_u32(off + 4u, uint32_t(lo0 >> 32));
    sts_u32(off + 8u, uint32_t(hi0));
    sts_u32(off + kOwnerPairStageBytes, uint32_t(lo1));
    sts_u32(off + kOwnerPairStageBytes + 4u, uint32_t(lo1 >> 32));
    sts_u32(off + kOwnerPairStageBytes + 8u, uint32_t(hi1));
  }
  producer_sync();
  constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;
  {
    const int task = ptid >> 6, row = ptid & 63, rec = row / kAttnRsRecElems,
              j = row - rec * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(task) * kOwnerPairStageBytes +
                          uint32_t(rec) * kOwnerPairRecBytes + uint32_t(j >> 1) * 4u;
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerPairSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);
    uint16_t *stream = reinterpret_cast<uint16_t *>(scratch + kOwnerPairStreamOff +
                                                    uint32_t(task) * kOwnerPairStreamBytes);
    const int grp = row >> 5, l = row & 31;
    stream[grp * kStreamHalfs + l] = b;
    if (l < kStreamHalfs - 32)
      stream[grp * kStreamHalfs + 32 + l] = 0;
    const int tok = task != 0 ? tok1 : tok0, cp = task != 0 ? cp1 : cp0;
    st_u16_if(!dry && (task == 0 || has1),
              reinterpret_cast<uint16_t *>(attn_out) + size_t(tok) * kH +
                  size_t(rank) * kOwnerRows + cp * 64 + row,
              b);
  }
  producer_sync();
  if (ptid < 2 * kWorld * kAgRecPerGroup) {
    const int grp = ptid / (kWorld * kAgRecPerGroup), i = ptid - grp * (kWorld * kAgRecPerGroup);
    const uint16_t *s0 =
        reinterpret_cast<const uint16_t *>(scratch + kOwnerPairStreamOff) + grp * kStreamHalfs;
    const uint16_t *s1 =
        reinterpret_cast<const uint16_t *>(scratch + kOwnerPairStreamOff + kOwnerPairStreamBytes) +
        grp * kStreamHalfs;
    ag_publish_group_if(!dry, peers, rank, epoch, tok0, cp0 * 2 + grp, s0, i);
    ag_publish_group_if(!dry && has1, peers, rank, epoch, tok1, cp1 * 2 + grp, s1, i);
  }
}

} // namespace coll
} // namespace m3ia
