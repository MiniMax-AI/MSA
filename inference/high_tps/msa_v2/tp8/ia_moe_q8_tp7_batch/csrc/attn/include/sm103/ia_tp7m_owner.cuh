#pragma once
// OWNER of the multi-request TP7 attention (ranks 1..7; the same arithmetic as rank0's OWNER in the
// index kernel): this rank's 896 rows of the layer's attention output. One task =
// (token, 64-row chunk cprime < 14), 14 N tasks per call:
//   - the 11 RS records of each of the seven attention ranks s = 1..7 at this rank's main IA arena
//     arena::inbox1_off(epoch, s, cprime, token, rec), polled until their tag is the slot epoch;
//   - every row summed over the sources in order from +0 (FP32 __fadd_rn: ((0 + r1) + r2) + ...
//     + r7; rank0 has no attention heads and is no source), one round to BF16;
//   - the BF16 rows into attn_out[token][896 rank + 64 cprime + row];
//   - the chunk's two 32-row groups (2 cprime, 2 cprime + 1) published as all-gather records to
//     the eight ranks' inbox2 (arena::inbox2_off(epoch, owner = rank, token, 6 group + part), part
//     < 6 = halfs 6 part .. 6 part + 5 of the 36-half group stream: 32 rows, then 4 zero halfs;
//     word 3 = the slot epoch; destination order remote 0..6 = the other ranks, 7 = this rank).
// Workers (ia_tp7m_oproj_plan.h): per CTA a producer worker (the 128 producer threads, 2 tasks per
// round) and a consumer worker (the 256 consumer threads, 4 tasks per round), the round's slots
// in a fixed order; a worker issues the record loads of its next round as soon as the current
// round's records are staged. A task's records, sum and stores depend on the task alone.
//
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ kh = 0 units,
// which never wait for an OWNER task. The producer worker of a CTA starts once its producer warps
// issued every OPROJ page of the CTA (the consumers' units need nothing more from them); the
// consumer worker starts after the CTA's OPROJ units. Slabs (16-B aligned shared memory, caller's
// choice): the producer worker's kOwnerProdSlabBytes may not overlap any shared memory the CTA's
// consumers use until their OPROJ units ended (e.g. the op scratch above the unit staging,
// unit_geom::kScratchEnd .. kOpScratchBytes); the consumer worker's kOwnerConsSlabBytes may reuse
// the units' B stages (the default: op scratch offset 0).
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_owner {

using tp7m_oproj::kOwnerChunks;
constexpr int kSources = kWorld - 1; // ranks 1..7
constexpr int kRecs = kAttnRsRecPerTok;
constexpr int kChunkRows = kOwnerRows / kOwnerChunks;                     // 64
constexpr uint32_t kSourceBytes = uint32_t(kRecs) * 16u;                  // 176
constexpr uint32_t kTaskStageBytes = uint32_t(kSources) * kSourceBytes;   // 1,232
constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;                     // 36
constexpr uint32_t kTaskStreamBytes = 2u * uint32_t(kAgGroupStreamBytes); // 144
constexpr int kPubsPerTask = 2 * kWorld * kAgRecPerGroup;                 // 96
__host__ __device__ constexpr uint32_t slab_bytes(int tasks) {
  return uint32_t(tasks) * (kTaskStageBytes + kTaskStreamBytes);
}
constexpr uint32_t kOwnerProdSlabBytes = slab_bytes(tp7m_oproj::kOwnerProdTasks); // 2,752
constexpr uint32_t kOwnerConsSlabBytes = slab_bytes(tp7m_oproj::kOwnerConsTasks); // 5,504
static_assert(kOwnerChunks == m3ia::kOwnerChunks && kChunkRows == 64 && kRecs == 11 &&
                  kAttnRsRecElems == 6 && kStreamHalfs == 36 && kAgRecPerGroup == 6 &&
                  kAgGroupStreamBytes == 6 * kAttnRsRecElems * 2 &&
                  kOwnerGroups == 2 * kOwnerChunks &&
                  kAgRecPerTok == kOwnerGroups * kAgRecPerGroup && kTaskStageBytes % 16 == 0 &&
                  slab_bytes(1) % 16 == 0,
              "OWNER geometry: 64-row chunks of 11 records, two 32-row groups of 6 AG records");
static_assert(unit_geom::kScratchEnd + kOwnerProdSlabBytes <= kOpScratchBytes &&
                  kOwnerConsSlabBytes <= unit_geom::kBStageEnd,
              "the default slabs: producers above the unit staging, consumers in the B stages");

struct OwnerArgs {
  uint8_t *const *peers;   // the eight ranks' main IA arenas (MegaArgs::result_peers)
  __nv_bfloat16 *attn_out; // [N][kH]: this rank's rows 896 rank .. 896 rank + 895
  int rank;                // the owner (1..7; the arithmetic is rank0's as well)
  int n_tokens;
  uint32_t epoch; // the slot epoch after the entry advance: record tags, inbox banks
};
__device__ __forceinline__ OwnerArgs owner_args(const MegaArgs &am, int n_tokens, uint32_t epoch) {
  return OwnerArgs{am.result_peers, am.attn_out, am.rank, n_tokens, epoch};
}

// All-gather record i (< 6 kWorld) of group `group` of token tok: destination remote = i / 6
// (0..6 the other ranks in rank order, 7 = this rank), part = i % 6.
__device__ __forceinline__ void ag_publish_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok, int group, const uint16_t *stream,
                                                 int i) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = remote == kWorld - 1 ? rank : remote + int(remote >= rank);
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec(peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0],
         w[1], w[2], epoch);
}

// The RS record loads of one worker round (thread t's share of the round's G x 77 records).
template <int kThreads, int G> struct RoundRecs {
  static constexpr int kIters = (G * kSources * kRecs + kThreads - 1) / kThreads;
  static_assert(kIters <= 32, "pending mask");
  const uint8_t *src[kIters];
  uint32_t dst[kIters];
  uint64_t lo[kIters], hi[kIters];
  uint32_t pending;
};
template <int kThreads, int G>
__device__ __forceinline__ void round_issue(const uint8_t *arena, uint32_t epoch, int k0,
                                            int nvalid, uint32_t stage_s, int t,
                                            RoundRecs<kThreads, G> &rc) {
  constexpr int kPerTask = kSources * kRecs; // 77
  rc.pending = 0u;
#pragma unroll
  for (int i = 0; i < RoundRecs<kThreads, G>::kIters; ++i) {
    const int idx = t + i * kThreads;
    rc.src[i] = arena;
    rc.dst[i] = stage_s;
    rc.lo[i] = 0u;
    rc.hi[i] = 0u;
    if (idx < nvalid * kPerTask) {
      const int g = idx / kPerTask, r = idx - g * kPerTask, sr = r / kRecs, rec = r - sr * kRecs;
      const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      rc.src[i] = arena + arena::inbox1_off(epoch, 1 + sr, cprime, tok, rec);
      rc.dst[i] = stage_s + uint32_t(g) * kTaskStageBytes + uint32_t(sr) * kSourceBytes +
                  uint32_t(rec) * 16u;
      ld_rec(rc.src[i], rc.lo[i], rc.hi[i]);
      rc.pending |= 1u << i;
    }
  }
}
// The tasks k0 .. k0 + nvalid - 1 (<= G) of one round on kThreads threads (t = the thread's index,
// sync = their barrier); the next round's loads (k_next, n_next; none for n_next = 0) go out once
// this round's records are staged.
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_round(const OwnerArgs &a, int k0, int nvalid, int k_next,
                                            int n_next, uint8_t *slab, int t, Sync sync,
                                            RoundRecs<kThreads, G> &rc) {
  constexpr int kIters = RoundRecs<kThreads, G>::kIters;
  constexpr int kRowIters = (G * kChunkRows + kThreads - 1) / kThreads;
  constexpr int kPubIters = (G * kPubsPerTask + kThreads - 1) / kThreads;
  const uint8_t *arena = a.peers[a.rank];
  const uint32_t stage_s = smem_u32(slab);
  uint16_t *stream = reinterpret_cast<uint16_t *>(slab + uint32_t(G) * kTaskStageBytes);
#pragma unroll 1
  while (rc.pending != 0u) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      if ((rc.pending >> i) & 1u) {
        if (uint32_t(rc.hi[i] >> 32) == a.epoch) {
          sts_128(rc.dst[i], make_uint4(uint32_t(rc.lo[i]), uint32_t(rc.lo[i] >> 32),
                                        uint32_t(rc.hi[i]), uint32_t(rc.hi[i] >> 32)));
          rc.pending &= ~(1u << i);
        } else {
          ld_rec(rc.src[i], rc.lo[i], rc.hi[i]);
        }
      }
    }
    if (rc.pending != 0u)
      __nanosleep(32);
  }
  if (n_next > 0)
    round_issue<kThreads, G>(arena, a.epoch, k_next, n_next, stage_s, t, rc);
  sync();
#pragma unroll
  for (int i = 0; i < kRowIters; ++i) {
    const int q = t + i * kThreads;
    if (q < nvalid * kChunkRows) {
      const int g = q / kChunkRows, row = q - g * kChunkRows;
      const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      const int rec = row / kAttnRsRecElems, j = row - rec * kAttnRsRecElems;
      const uint32_t base =
          stage_s + uint32_t(g) * kTaskStageBytes + uint32_t(rec * 16 + (j >> 1) * 4);
      float acc = 0.f;
#pragma unroll
      for (int sr = 0; sr < kSources; ++sr) {
        const uint32_t w = lds_u32(base + uint32_t(sr) * kSourceBytes);
        acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
      }
      const uint16_t b = f32_to_bf16_bits(acc);
      const int grp = row >> 5, l = row & 31;
      uint16_t *st = stream + g * 2 * kStreamHalfs + grp * kStreamHalfs;
      st[l] = b;
      if (l < kStreamHalfs - 32)
        st[32 + l] = 0;
      reinterpret_cast<uint16_t *>(a.attn_out)[size_t(tok) * kH + size_t(a.rank) * kOwnerRows +
                                               size_t(cprime) * kChunkRows + row] = b;
    }
  }
  sync();
#pragma unroll
  for (int i = 0; i < kPubIters; ++i) {
    const int idx = t + i * kThreads;
    if (idx < nvalid * kPubsPerTask) {
      // destination-major: the 12 nvalid records one destination receives are consecutive lanes
      const int per_dst = 2 * kAgRecPerGroup * nvalid;
      const int remote = idx / per_dst, rd = idx - remote * per_dst, g = rd / (2 * kAgRecPerGroup),
                rr = rd - g * (2 * kAgRecPerGroup);
      const int grp = rr / kAgRecPerGroup,
                ri = remote * kAgRecPerGroup + (rr - grp * kAgRecPerGroup);
      const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      ag_publish_group(a.peers, a.rank, a.epoch, tok, cprime * 2 + grp,
                       stream + g * 2 * kStreamHalfs + grp * kStreamHalfs, ri);
    }
  }
  // the next round stages its records (read by this round's sum, before the second barrier) and
  // writes its streams (read by this publish) only behind its own first barrier
}
// The rounds of one worker (first slot slot0, G tasks per round).
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_worker(const OwnerArgs &a, int slot0, uint8_t *slab, int t,
                                             Sync sync) {
  const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
  constexpr int kSlots = tp7m_oproj::kOwnerRoundSlots;
  const auto count = [&](int k) { return k < tasks ? (tasks - k < G ? tasks - k : G) : 0; };
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  if (slot0 < tasks)
    round_issue<kThreads, G>(a.peers[a.rank], a.epoch, slot0, count(slot0), smem_u32(slab), t, rc);
#pragma unroll 1
  for (int k = slot0; k < tasks; k += kSlots)
    owner_round<kThreads, G>(a, k, count(k), k + kSlots, count(k + kSlots), slab, t, sync, rc);
}
struct ProducerSync {
  __device__ __forceinline__ void operator()() const { producer_sync(); }
};
struct ConsumerSync {
  __device__ __forceinline__ void operator()() const { consumer_sync(); }
};
// The CTA's producer worker (all 128 producer threads, ptid = 0..127).
__device__ __forceinline__ void owner_run_producers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int ptid) {
  owner_worker<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(a, tp7m_oproj::owner_prod_slot0(cta),
                                                              slab, ptid, ProducerSync{});
}
// The CTA's consumer worker (all 256 consumer threads, tid = 0..255).
__device__ __forceinline__ void owner_run_consumers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int tid) {
  owner_worker<kConsumerThreads, tp7m_oproj::kOwnerConsTasks>(a, tp7m_oproj::owner_cons_slot0(cta),
                                                              slab, tid, ConsumerSync{});
}

} // namespace tp7m_owner
} // namespace m3ia
