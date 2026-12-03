#pragma once
// OWNER of the multi-request TP7 attention (ranks 1..7; the same arithmetic as rank0's OWNER in
// indexer_batch_owner.cuh): this rank's 896 rows of the layer's attention output. One task =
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
// Workers (ia_tp7m_oproj_plan.h): per CTA a producer worker (the 128 producer threads,
// kOwnerProdTasks tasks per round, round 0 only: tasks r cta .. r cta + r - 1, r =
// tp7m_oproj::owner_round0_per_cta(N) = 0, 12 or 18) and the later rounds (kOwnerConsTasks tasks
// per round: the run of rounds of the CTA's ITEM finish rank, owner_joint_range) on all 384
// threads (owner_run_joint: the producer threads join after their round 0). Inside a round one
// thread per (task, record) pair holds the seven sources' copies of its record in registers (polled
// for their tags), sums its six rows there (rounded to bf16 in registers), issues the record loads
// of its next round, then stores the rows into the round's stream buffer (two, alternating by
// round); one barrier per round precedes the publication. A task's records, sum and stores depend
// on the task alone.
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ units (whole-K
// units in this kernel), which never wait for an OWNER task. The producer worker of
// a CTA starts once its producer warps issued every OPROJ page of the CTA (the consumers' units
// need nothing more from them); the later rounds (owner_run_joint, all 384 threads) start after the
// CTA's OPROJ units (their first barrier waits for the consumers) and after the producers' round 0.
// Slabs (16-B aligned shared memory, caller's choice): the producer worker's kOwnerProdSlabBytes
// may not overlap any shared memory the CTA's consumers use until their OPROJ units ended (e.g. the
// op scratch above the unit staging, unit_geom::kScratchEnd .. kOpScratchBytes); the consumer
// worker's kOwnerConsSlabBytes may reuse the units' B stages (the default: op scratch offset 0). A
// slab holds the worker's two stream buffers.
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
// A worker's slab: two stream buffers of its G tasks (the rounds alternate them; the sources'
// records stay in registers).
__host__ __device__ constexpr uint32_t slab_bytes(int tasks) {
  return 2u * uint32_t(tasks) * kTaskStreamBytes;
}
constexpr uint32_t kOwnerProdSlabBytes = slab_bytes(tp7m_oproj::kOwnerProdTasks); // 1,728
constexpr uint32_t kOwnerConsSlabBytes =
    slab_bytes(tp7m_oproj::kOwnerConsTasks); // 5,760 (20 tasks)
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

// ag_publish_group with the destination index already split: remote (0..6 the other ranks in rank
// order, 7 = this rank) and part (< 6).
__device__ __forceinline__ void ag_publish_rp(uint8_t *const *peers, int rank, uint32_t epoch,
                                              int tok, int group, const uint16_t *stream,
                                              int remote, int part) {
  const int peer = remote == kWorld - 1 ? rank : remote + int(remote >= rank);
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec(peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0],
         w[1], w[2], epoch);
}
// The all-gather publications of a thread in a full round (nvalid = G): for each of its publication
// indices idx = t + i kThreads < G kPubsPerTask the destination slot (before the round's rotation),
// the round task g2, the group (of the chunk's two) and the part -- the decode of owner_round's
// general loop, a function of the thread and G alone, so it is formed once per worker, not per
// round. Bit 31: valid; bits 0..2 slot, 3..7 g2, 8 group, 9..11 part.
template <int kThreads, int G> struct PubPlan {
  static constexpr int kIters = (G * kPubsPerTask + kThreads - 1) / kThreads;
  uint32_t e[kIters];
};
template <int kThreads, int G> __device__ __forceinline__ PubPlan<kThreads, G> pub_plan(int t) {
  static_assert(G <= 31 && kWorld == 8 && kAgRecPerGroup <= 8,
                "the plan's fields: slot 3 bits, g2 5 bits, part 3 bits");
  PubPlan<kThreads, G> pp;
#pragma unroll
  for (int i = 0; i < PubPlan<kThreads, G>::kIters; ++i) {
    const int idx = t + i * kThreads;
    const int per_dst = 2 * kAgRecPerGroup * G;
    const int slot = idx / per_dst, rd = idx - slot * per_dst;
    const int g2 = rd / (2 * kAgRecPerGroup), rr = rd - g2 * (2 * kAgRecPerGroup);
    const int grp = rr / kAgRecPerGroup, part = rr - grp * kAgRecPerGroup;
    pp.e[i] = idx < G * kPubsPerTask ? (0x80000000u | uint32_t(slot) | (uint32_t(g2) << 3) |
                                        (uint32_t(grp) << 8) | (uint32_t(part) << 9))
                                     : 0u;
  }
  return pp;
}

// One worker round: (task, record) pairs, one per thread (t < G x 11): the seven sources' copies of
// record rec of task g in registers (each a 16-B record polled until its tag is the slot epoch),
// the six rows of the record summed over the sources there, then the bf16 rows into the round's
// stream buffer. Two stream buffers alternate by round, so one barrier per round (between the
// stream stores and the publication) orders every use: a stream buffer is rewritten two rounds
// later, after the next round's barrier, which every thread reaches only after this round's
// publication and attn_out stores.
template <int kThreads, int G> struct RoundRecs {
  static constexpr int kPairs =
      G * kRecs; // 220 (joint worker, kOwnerConsTasks = 20), 66 (producer)
  static_assert(kPairs <= kThreads, "one (task, record) pair per thread and round");
  const uint8_t *src0; // source 1's copy of the thread's record (source s at + (s - 1) kSrcStride)
  uint64_t lo[kSources], hi[kSources];
  uint32_t pending; // bit sr: source 1 + sr's copy not yet tagged with the epoch
};
constexpr size_t kSrcStride = arena::inbox1_off(0u, 2, 0, 0, 0) - arena::inbox1_off(0u, 1, 0, 0, 0);
static_assert(arena::inbox1_off(1u, 5, 3, 7, 4) - arena::inbox1_off(1u, 1, 3, 7, 4) ==
                  4 * kSrcStride,
              "the sources of a record at a constant stride");
template <int kThreads, int G>
__device__ __forceinline__ void round_issue(const uint8_t *arena, uint32_t epoch, int k0,
                                            int nvalid, int t, RoundRecs<kThreads, G> &rc) {
  rc.pending = 0u;
  if (t < nvalid * kRecs) {
    const int g = t / kRecs, rec = t - g * kRecs;
    const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
    rc.src0 = arena + arena::inbox1_off(epoch, 1, cprime, tok, rec);
#pragma unroll
    for (int sr = 0; sr < kSources; ++sr)
      ld_rec(rc.src0 + size_t(sr) * kSrcStride, rc.lo[sr], rc.hi[sr]);
    rc.pending = (1u << kSources) - 1u;
  }
}
// The tasks k0 .. k0 + nvalid - 1 (<= G) of round `round` on kThreads threads (t = the thread's
// index, sync = their barrier); the next round's loads (k_next, n_next; none for n_next = 0) go out
// once this round's sums are formed.
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_round(const OwnerArgs &a, int k0, int nvalid, int k_next,
                                            int n_next, int round, uint8_t *slab, int t, Sync sync,
                                            RoundRecs<kThreads, G> &rc,
                                            const PubPlan<kThreads, G> &pp) {
  constexpr int kPairIters = (G * kChunkRows / 2 + kThreads - 1) / kThreads;
  constexpr int kPubIters = (G * kPubsPerTask + kThreads - 1) / kThreads;
  const uint8_t *arena = a.peers[a.rank];
  uint16_t *stream =
      reinterpret_cast<uint16_t *>(slab + uint32_t(round & 1) * uint32_t(G) * kTaskStreamBytes);
  const bool mine = t < nvalid * kRecs;
#pragma unroll 1
  while (rc.pending != 0u) {
#pragma unroll
    for (int sr = 0; sr < kSources; ++sr)
      if (((rc.pending >> sr) & 1u) && uint32_t(rc.hi[sr] >> 32) == a.epoch)
        rc.pending &= ~(1u << sr);
    if (rc.pending == 0u)
      break;
    // the pending records are loaded again at once (no back-off: the loads' own round trip
    // paces the polls, as the OPROJ O-image gate's back-to-back polls)
#pragma unroll
    for (int sr = 0; sr < kSources; ++sr)
      if ((rc.pending >> sr) & 1u)
        ld_rec(rc.src0 + size_t(sr) * kSrcStride, rc.lo[sr], rc.hi[sr]);
  }
  // the record's six rows (6 rec .. 6 rec + 5 of the 64-row chunk; rows 64, 65 of record 10 do not
  // exist) as three row pairs (the two halves of one 32-bit word of each source's record): each
  // row's sum over the sources in order from +0 as two lanes of add.rn.f32x2 (each lane the scalar
  // __fadd_rn chain of its row), one BF16x2 rounding
  static_assert(kAttnRsRecElems == 6 && kChunkRows % 2 == 0 && (kStreamHalfs - 32) % 2 == 0,
                "OWNER row pairs: inside one record word and one 32-row group");
  uint32_t b2[3];
  int g = 0, rec = 0;
  if (mine) {
    g = t / kRecs;
    rec = t - g * kRecs;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      uint64_t acc2 = 0u; // (+0, +0)
#pragma unroll
      for (int sr = 0; sr < kSources; ++sr) {
        const uint32_t w = p == 0 ? uint32_t(rc.lo[sr])
                                  : (p == 1 ? uint32_t(rc.lo[sr] >> 32) : uint32_t(rc.hi[sr]));
        acc2 = fx2_add(acc2, fx2(bf16_lo(w), bf16_hi(w)));
      }
      b2[p] =
          pack_bf16x2(fx2_lo(acc2), fx2_hi(acc2)); // row in the low half, row + 1 in the high half
    }
  }
  if (n_next > 0) // the next round's records (the registers above are consumed)
    round_issue<kThreads, G>(arena, a.epoch, k_next, n_next, t, rc);
  if (mine) {
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const int row = 6 * rec + 2 * p;
      if (row < kChunkRows) {
        const int grp = row >> 5, l = row & 31;
        *reinterpret_cast<uint32_t *>(stream + g * 2 * kStreamHalfs + grp * kStreamHalfs + l) =
            b2[p];
      }
    }
  }
  sync();
  if (nvalid == G) { // a full round: the decode of the general loop below from the worker's plan
                     // (the same records)
    static_assert(PubPlan<kThreads, G>::kIters == kPubIters,
                  "the plan covers the round's publication indices");
    const int rot = (k0 / G) % kWorld;
#pragma unroll
    for (int i = 0; i < kPubIters; ++i) {
      const uint32_t e = pp.e[i];
      if ((e >> 31) != 0u) {
        const int slot = int(e & 7u), g2 = int((e >> 3) & 31u), grp = int((e >> 8) & 1u),
                  part = int((e >> 9) & 7u);
        const int task = k0 + g2, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
        ag_publish_rp(a.peers, a.rank, a.epoch, tok, cprime * 2 + grp,
                      stream + g2 * 2 * kStreamHalfs + grp * kStreamHalfs, (slot + rot) % kWorld,
                      part);
      }
    }
  } else
#pragma unroll
    for (int i = 0; i < kPubIters; ++i) {
      const int idx = t + i * kThreads;
      if (idx < nvalid * kPubsPerTask) {
        // destination-major: the 12 nvalid records one destination receives are consecutive lanes;
        // the destinations in a rotated order (the round's first destination = (k0 / G) mod 8, a
        // different one for each CTA and round), so the ranks' CTAs do not all send to the same
        // rank at the same time; this loop runs for a short last round only (full rounds take the
        // plan above), whose divisor is the runtime per_dst
        const int per_dst = 2 * kAgRecPerGroup * nvalid;
        const int slot = idx / per_dst;
        const int rd = idx - slot * per_dst, g2 = rd / (2 * kAgRecPerGroup),
                  rr = rd - g2 * (2 * kAgRecPerGroup);
        const int remote = (slot + (k0 / G) % kWorld) % kWorld;
        const int grp = rr / kAgRecPerGroup,
                  ri = remote * kAgRecPerGroup + (rr - grp * kAgRecPerGroup);
        const int task = k0 + g2, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
        ag_publish_group(a.peers, a.rank, a.epoch, tok, cprime * 2 + grp,
                         stream + g2 * 2 * kStreamHalfs + grp * kStreamHalfs, ri);
      }
    }
  // then this rank's attn_out rows (the same bf16 values, read back from the streams): the
  // all-gather records, which the next layer's ranks wait for, go out first
#pragma unroll
  for (int i = 0; i < kPairIters;
       ++i) { // two rows per 32-bit store (an even row: 4-byte aligned in attn_out)
    const int q2 = t + i * kThreads;
    if (q2 < nvalid * (kChunkRows / 2)) {
      const int g2 = q2 / (kChunkRows / 2), row = 2 * (q2 - g2 * (kChunkRows / 2));
      const int task = k0 + g2, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      const int grp = row >> 5, l = row & 31;
      *reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(a.attn_out) + size_t(tok) * kH +
                                    size_t(a.rank) * kOwnerRows + size_t(cprime) * kChunkRows +
                                    row) =
          *reinterpret_cast<const uint32_t *>(stream + g2 * 2 * kStreamHalfs + grp * kStreamHalfs +
                                              l);
    }
  }
  // the next round writes the other stream buffer; this one is rewritten only after the next
  // round's barrier
}
// The rounds of one worker (first slot `first`, then next(k); size(k) tasks per round, at most G).
// (The rounds' task ranges: round 0 on the producer workers alone, tp7m_oproj::owner_prod_slot0 /
// _next / _size; every later round on the joint worker, the finish rank's run of rounds
// tp7m_oproj::owner_joint_range.)
template <int kThreads, int G, class Sync, class Next, class Size>
__device__ __forceinline__ void owner_worker(const OwnerArgs &a, int first, Next next, Size size,
                                             uint8_t *slab, int t, Sync sync) {
  const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
  const auto count = [&](int k) {
    return k < tasks ? (tasks - k < size(k) ? tasks - k : size(k)) : 0;
  };
  // the four zero halves after the 32 rows of each group of both stream buffers (never rewritten by
  // the rounds); the first round's barrier orders them before the publication
  static_assert(2 * kStreamHalfs * 2 % 4 == 0 && (kStreamHalfs - 32) * 2 == 8,
                "two zero words per group");
  for (int i = t; i < 2 * G * 2; i += kThreads) { // (buffer, task, group)
    uint16_t *st = reinterpret_cast<uint16_t *>(slab) + i * kStreamHalfs + 32;
    *reinterpret_cast<uint2 *>(st) = make_uint2(0u, 0u);
  }
  static_assert(2u * uint32_t(G) * kTaskStreamBytes <= slab_bytes(G) && (kStreamHalfs * 2) % 8 == 0,
                "two stream buffers fit the worker's slab; the zero halves 8-B aligned");
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  const PubPlan<kThreads, G> pp = pub_plan<kThreads, G>(t);
  if (first < tasks)
    round_issue<kThreads, G>(a.peers[a.rank], a.epoch, first, count(first), t, rc);
  int round = 0;
#pragma unroll 1
  for (int k = first; k < tasks; ++round) {
    const int kn = next(k);
    owner_round<kThreads, G>(a, k, count(k), kn, count(kn), round, slab, t, sync, rc, pp);
    k = kn;
  }
}
struct ProducerSync {
  __device__ __forceinline__ void operator()() const { producer_sync(); }
};
// The CTA's producer worker (all 128 producer threads, ptid = 0..127).
__device__ __forceinline__ void owner_run_producers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int ptid) {
  owner_worker<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(
      a, tp7m_oproj::owner_prod_slot0(a.n_tokens, cta),
      [cta, n = a.n_tokens](int k) { return tp7m_oproj::owner_prod_next(n, cta, k); },
      [](int k) { return tp7m_oproj::owner_prod_size(k); }, slab, ptid, ProducerSync{});
}
// The CTA's later rounds on all 384 threads: the run of rounds of the CTA's ITEM finish rank
// (orank) on the consumer slab, with the producer threads (idle after their round 0) joining
// every round: the (task, record) pairs stay on threads 0..219 (the consumer warps; kOwnerConsTasks
// = 20), the publications and attn_out stores go over 384 threads (five publications per
// thread, the PubPlan path), one CTA barrier (bar.sync 0, every thread of the CTA) per round.
// Called by every thread after its OPROJ part (the consumers after their units, the producers after
// their round 0); the slab is the consumer worker's (the B stages), which the producer threads
// touch only after the first round's barrier (the zero halves, the record loads and the stream
// stores are on threads below 220, all consumer threads).
struct CtaSync {
  __device__ __forceinline__ void operator()() const { __syncthreads(); }
};
__device__ __forceinline__ void owner_run_joint(const OwnerArgs &a, int orank, uint8_t *slab,
                                                int tid) {
  static_assert(tp7m_oproj::kOwnerConsTasks * kRecs <= kConsumerThreads &&
                    2 * 2 * tp7m_oproj::kOwnerConsTasks <= kConsumerThreads,
                "the joint rounds' record pairs and zero halves are on consumer threads");
  // the rank's contiguous run of rounds of kOwnerConsTasks (the call's last round may be short)
  const tp7m_oproj::OwnerRange o = tp7m_oproj::owner_joint_range(a.n_tokens, orank);
  const int hi = o.hi;
  owner_worker<kBlock, tp7m_oproj::kOwnerConsTasks>(
      a, o.lo < hi ? o.lo : tp7m_oproj::kOwnerNoSlot,
      [hi](int k) {
        return k + tp7m_oproj::kOwnerConsTasks < hi ? k + tp7m_oproj::kOwnerConsTasks
                                                    : tp7m_oproj::kOwnerNoSlot;
      },
      [hi](int k) {
        return hi - k < tp7m_oproj::kOwnerConsTasks ? hi - k : tp7m_oproj::kOwnerConsTasks;
      },
      slab, tid, CtaSync{});
}
} // namespace tp7m_owner
} // namespace m3ia
