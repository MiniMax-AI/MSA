#pragma once
// OWNER of the multi-request TP7 attention (ranks 1..7): this rank's rows of the layer's attention
// output in the instance's owner geometry (ia_tp7m_oproj_plan.h Owners: the attention ranks 1..7
// own 1024 rows each, rank0 none). One task = (token, 64-row chunk cprime < 16), 16 N tasks per
// call:
//   - the 11 RS records of each of the seven attention ranks s = 1..7 at this rank's main IA arena
//     Owners::inbox1_off(epoch, s, cprime, token, rec), polled until their tag is the slot epoch;
//   - every row summed over the sources in order from +0 (FP32 __fadd_rn: ((0 + r1) + r2) + ...
//     + r7; rank0 has no attention heads and is no source), one round to BF16;
//   - the BF16 rows into attn_out[token][1024 (rank - 1) + 64 cprime + row];
//   - the chunk's two 32-row groups (2 cprime, 2 cprime + 1) published as all-gather records to
//     the eight ranks' inbox2 (Owners::inbox2_off(epoch, owner = rank, token, 6 group + part), part
//     < 6 = halfs 6 part .. 6 part + 5 of the 36-half group stream: 32 rows, then 4 zero halfs;
//     word 3 = the slot epoch; destination order remote 0..6 = the other ranks, 7 = this rank).
// Workers (ia_tp7m_oproj_plan.h): per CTA a producer worker (the 128 producer threads, 2 tasks per
// round) and a consumer worker (the 256 consumer threads, 5 tasks per round), one split for every N
// of the segment (one round at N <= 64: 1,024 tasks at most), the round's slots in a fixed order.
// A task's records, sum and stores depend on the task alone. Every address of a round (the stage
// words of its rows, its stream halfs and attn_out rows, its all-gather destinations and stream
// words) is formed before the round's record polls, so the work after the records arrived is the
// sums, the stores and the publications only.
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ kh = 0 units,
// which never wait for an OWNER task, and (every worker of the layer kernel, before its first
// record loads) for this rank's pair line, whose arrivals the kh = 1 units make after their own
// pass, never behind an OWNER task (before the pass they wait only for the O-image gate). The
// producer worker of a CTA starts once its producer warps issued every OPROJ page of the CTA and
// the CTA's consumers ended their OPROJ units (named barrier kBarOprojOwner,
// ia_tp7m_oproj_phase.cuh: the consumers' units need nothing more from the producers, so they
// always arrive); the consumer worker starts after the CTA's OPROJ units. Slabs (16-B aligned
// shared memory, caller's choice): the producer worker's kOwnerProdSlabBytes may not overlap any
// shared memory the CTA's consumers use until their OPROJ units ended (e.g. the op scratch above
// the unit staging, unit_geom::kScratchEnd .. kOpScratchBytes); the consumer worker's
// kOwnerConsSlabBytes may reuse the units' B stages (the default: op scratch offset 0).
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_owner {

using tp7m_oproj::kOwnerChunks;
using tp7m_oproj::Owners;
constexpr int kSources = kWorld - 1; // ranks 1..7
constexpr int kRecs = kAttnRsRecPerTok;
constexpr int kChunkRows = Owners::kRows / kOwnerChunks;                  // 64
constexpr uint32_t kSourceBytes = uint32_t(kRecs) * 16u;                  // 176
constexpr uint32_t kTaskStageBytes = uint32_t(kSources) * kSourceBytes;   // 1,232
constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;                     // 36
constexpr uint32_t kTaskStreamBytes = 2u * uint32_t(kAgGroupStreamBytes); // 144
constexpr int kPubsPerTask = 2 * kWorld * kAgRecPerGroup;                 // 96
__host__ __device__ constexpr uint32_t slab_bytes(int tasks) {
  return uint32_t(tasks) * (kTaskStageBytes + kTaskStreamBytes);
}
constexpr uint32_t kOwnerProdSlabBytes = slab_bytes(tp7m_oproj::kOwnerProdTasks); // 2,752 (2 tasks)
constexpr uint32_t kOwnerConsSlabBytes = slab_bytes(tp7m_oproj::kOwnerConsTasks); // 6,880 (5 tasks)
static_assert(kOwnerChunks == Owners::kChunks && kChunkRows == 64 && kRecs == 11 &&
                  kAttnRsRecElems == 6 && kStreamHalfs == 36 && kAgRecPerGroup == 6 &&
                  kAgGroupStreamBytes == 6 * kAttnRsRecElems * 2 &&
                  Owners::kGroups == 2 * kOwnerChunks &&
                  Owners::kAgRecPerTok == Owners::kGroups * kAgRecPerGroup &&
                  kTaskStageBytes % 16 == 0 && slab_bytes(1) % 16 == 0,
              "OWNER geometry: 64-row chunks of 11 records, two 32-row groups of 6 AG records");
static_assert(unit_geom::kScratchEnd + kOwnerProdSlabBytes <= kOpScratchBytes &&
                  kOwnerConsSlabBytes <= unit_geom::kBStageEnd,
              "the default slabs: producers above the unit staging, consumers in the B stages");

// Every call of the instance runs its OWNER tasks in one round (owner_tasks(N) = 16 N <= the
// round's slots at every N <= kNMax).
constexpr bool kOneRound =
    tp7m_oproj::owner_tasks(tp7m_policy::kNMax) <= tp7m_oproj::kOwnerRoundSlots;
struct OwnerArgs {
  uint8_t *const *peers;   // the eight ranks' main IA arenas (MegaArgs::result_peers)
  __nv_bfloat16 *attn_out; // [N][kH]: this rank's rows Owners::row0(rank) .. + 1023
  int rank;                // the owner (1..7)
  int n_tokens;
  uint32_t epoch; // the slot epoch after the entry advance: record tags, inbox banks
  // The start gate of the workers (nullptr: none): a counter word and its target (the layer kernel,
  // on every CTA: this rank's pair line kCntOprojPair word 0 and 56 x use, i.e. every K-half-1
  // unit of the rank stored its pair records; an RS record of the call follows its K-half-0 unit,
  // which waits for its K-half-1 partner's records). Such a worker's record polls begin only once
  // the word reached its target (a scheduling gate: the records validate themselves, no acquire is
  // needed), so they do not load the L2 during the OPROJ units' loads.
  const uint32_t *gate_word;
  uint32_t gate_target;
};
__device__ __forceinline__ OwnerArgs owner_args(const MegaArgs &am, int n_tokens, uint32_t epoch,
                                                const uint32_t *gate_word = nullptr,
                                                uint32_t gate_target = 0u) {
  return OwnerArgs{am.result_peers, am.attn_out, am.rank, n_tokens, epoch, gate_word, gate_target};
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
      rc.src[i] = arena + Owners::inbox1_off(epoch, 1 + sr, cprime, tok, rec);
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
  // The round's row and publish addresses depend on the task indices only, not on the records:
  // formed here, while the worker waits for its records, so that the work after their arrival is
  // the sums, the stores and the publications themselves (the same rows, values, stores and
  // records, in the same order).
  uint32_t row_base[kRowIters]; // stage address of the row's source-0 word
  uint16_t *row_st[kRowIters];  // the row's half in the round's stream
  uint16_t *row_out[kRowIters]; // the row in attn_out
  bool row_hi[kRowIters], row_pad[kRowIters], row_ok[kRowIters];
#pragma unroll
  for (int i = 0; i < kRowIters; ++i) {
    const int q = t + i * kThreads;
    row_ok[i] = q < nvalid * kChunkRows;
    const int qq = row_ok[i] ? q : 0;
    const int g = qq / kChunkRows, row = qq - g * kChunkRows;
    const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
    const int rec = row / kAttnRsRecElems, j = row - rec * kAttnRsRecElems;
    row_base[i] = stage_s + uint32_t(g) * kTaskStageBytes + uint32_t(rec * 16 + (j >> 1) * 4);
    row_hi[i] = (j & 1) != 0;
    const int grp = row >> 5, l = row & 31;
    row_st[i] = stream + g * 2 * kStreamHalfs + grp * kStreamHalfs + l;
    row_pad[i] = l < kStreamHalfs - 32;
    row_out[i] = reinterpret_cast<uint16_t *>(a.attn_out) + size_t(tok) * kH +
                 size_t(Owners::row0(a.rank)) + size_t(cprime) * kChunkRows + row;
  }
  uint8_t *pub_dst[kPubIters];        // the all-gather record's destination
  const uint32_t *pub_src[kPubIters]; // its three stream words
  bool pub_ok[kPubIters];
#pragma unroll
  for (int i = 0; i < kPubIters; ++i) {
    const int idx = t + i * kThreads;
    pub_ok[i] = idx < nvalid * kPubsPerTask;
    const int ii = pub_ok[i] ? idx : 0;
    // destination-major: the 12 nvalid records one destination receives are consecutive lanes
    const int per_dst = 2 * kAgRecPerGroup * nvalid;
    const int remote = ii / per_dst, rd = ii - remote * per_dst, g = rd / (2 * kAgRecPerGroup),
              rr = rd - g * (2 * kAgRecPerGroup);
    const int grp = rr / kAgRecPerGroup, ri = remote * kAgRecPerGroup + (rr - grp * kAgRecPerGroup);
    const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
    // all-gather record ri (< 6 kWorld) of group cprime * 2 + grp of token tok: destination dst_r =
    // ri / 6 (0..6 the other ranks in rank order, 7 = this rank), part = ri % 6 (stream halfs 6
    // part .. 6 part + 5: words 3 part ..)
    const int dst_r = ri / kAgRecPerGroup, part = ri - dst_r * kAgRecPerGroup;
    const int peer = dst_r == kWorld - 1 ? a.rank : dst_r + int(dst_r >= a.rank);
    pub_dst[i] = a.peers[peer] + Owners::inbox2_off(a.epoch, a.rank, tok,
                                                    (cprime * 2 + grp) * kAgRecPerGroup + part);
    pub_src[i] =
        reinterpret_cast<const uint32_t *>(stream + g * 2 * kStreamHalfs + grp * kStreamHalfs) +
        part * 3;
  }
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
    // no back-off sleep: every pending record was re-issued above, the next pass waits for those
    // loads
  }
  // the next round's loads: none at any N of the instance (every call's tasks in one round,
  // static_assert in ia_tp7m_oproj_plan.h), so the code after the polls holds only the sums, the
  // stores and the publications (fewer cold instructions on the critical path after the last
  // record)
  if constexpr (!kOneRound)
    if (n_next > 0)
      round_issue<kThreads, G>(arena, a.epoch, k_next, n_next, stage_s, t, rc);
  sync();
  // every row's stage words loaded first (a !row_ok row reads the round's first row, discarded),
  // then the same sums and stores
  uint32_t rw[kRowIters][kSources];
#pragma unroll
  for (int i = 0; i < kRowIters; ++i)
#pragma unroll
    for (int sr = 0; sr < kSources; ++sr)
      rw[i][sr] = lds_u32(row_base[i] + uint32_t(sr) * kSourceBytes);
#pragma unroll
  for (int i = 0; i < kRowIters; ++i) {
    if (row_ok[i]) {
      float acc = 0.f;
#pragma unroll
      for (int sr = 0; sr < kSources; ++sr)
        acc = __fadd_rn(acc, row_hi[i] ? bf16_hi(rw[i][sr]) : bf16_lo(rw[i][sr]));
      const uint16_t b = f32_to_bf16_bits(acc);
      row_st[i][0] = b;
      if (row_pad[i])
        row_st[i][32] = 0;
      // this rank's attn_out row, before the barrier that precedes the all-gather records (the
      // order: every output of the round is stored before its records are published)
      *row_out[i] = b;
    }
  }
  sync();
  // every publication's stream words loaded first (a !pub_ok slot reads the round's first,
  // discarded)
  uint32_t pw[kPubIters][3];
#pragma unroll
  for (int i = 0; i < kPubIters; ++i) {
    pw[i][0] = pub_src[i][0];
    pw[i][1] = pub_src[i][1];
    pw[i][2] = pub_src[i][2];
  }
#pragma unroll
  for (int i = 0; i < kPubIters; ++i)
    if (pub_ok[i])
      st_rec(pub_dst[i], pw[i][0], pw[i][1], pw[i][2], a.epoch);
  // the next round stages its records (read by this round's sum, before the second barrier) and
  // writes its streams (read by this publish) only behind its own first barrier
}
// The round of one worker (first slot slot0, G tasks, kSlots slots per round): every call of the
// instance runs its tasks in one round (kOneRound).
template <int kThreads, int G, int kSlots, class Sync>
__device__ __forceinline__ void owner_worker(const OwnerArgs &a, int slot0, uint8_t *slab, int t,
                                             Sync sync) {
  const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
  const auto count = [&](int k) { return k < tasks ? (tasks - k < G ? tasks - k : G) : 0; };
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  if (slot0 >= tasks)
    return;
  static_assert(kOneRound, "every call's OWNER tasks in one round");
  // The gate word first (the rank's pair line, on every CTA): the record polls do not load the L2
  // while the items and the OPROJ units run (liveness: the pair line's arrivals depend on ITEM and
  // OPROJ only, never on OWNER); then the round's record loads, polls, sums, stores and
  // publications.
  const int n = count(slot0);
  if (a.gate_word != nullptr) {
    if (t == 0)
      while (!counter_reached(ld_relaxed_gpu(a.gate_word), a.gate_target)) {
      }
    sync();
  }
  round_issue<kThreads, G>(a.peers[a.rank], a.epoch, slot0, n, smem_u32(slab), t, rc);
  owner_round<kThreads, G>(a, slot0, n, slot0 + kSlots, 0, slab, t, sync, rc);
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
  owner_worker<kProducerThreads, tp7m_oproj::kOwnerProdTasks, tp7m_oproj::kOwnerRoundSlots>(
      a, tp7m_oproj::owner_prod_slot0(cta), slab, ptid, ProducerSync{});
}
// The CTA's consumer worker (all 256 consumer threads, tid = 0..255).
__device__ __forceinline__ void owner_run_consumers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int tid) {
  owner_worker<kConsumerThreads, tp7m_oproj::kOwnerConsTasks, tp7m_oproj::kOwnerRoundSlots>(
      a, tp7m_oproj::owner_cons_slot0(cta), slab, tid, ConsumerSync{});
}

} // namespace tp7m_owner
} // namespace m3ia
