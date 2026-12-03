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
//     word 3 = the slot epoch; destination order remote 0..6 = the other ranks, 7 = this rank),
//     each group's records formed in the registers of the warp that summed its 32 rows (shuffles).
// Workers (ia_tp7m_oproj_plan.h): per CTA a producer worker (the 128 producer threads, 2 tasks per
// round) and a consumer worker (the 256 consumer threads, 4 tasks per round), the round's slots in
// a fixed order (one round per call at every N of the instance, kOneRound). A round's sum / publish
// code first runs once dry (no global access) while its record loads are in flight, then for real
// (owner_round). A task's records, sum and stores depend on the task alone. One worker barrier per
// round: the staged records before the row sums.
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ kh = 0 units,
// which never wait for an OWNER task. Both workers of a CTA start after the CTA barrier that
// follows the CTA's OPROJ units (ia_tp7m_body.cuh), which needs nothing but the CTA's own units.
// Slabs (16-B aligned shared memory, caller's choice): the producer worker's kOwnerProdSlabBytes
// may not overlap any shared memory the CTA's consumers use until their OPROJ units ended (e.g. the
// op scratch above the unit staging, unit_geom::kScratchEnd .. kOpScratchBytes); the consumer
// worker's kOwnerConsSlabBytes may reuse the units' B stages (the default: op scratch offset 0).
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_owner {

using tp7m_oproj::kOwnerChunks;
constexpr int kSources = kWorld - 1; // ranks 1..7
constexpr int kRecs = kAttnRsRecPerTok;
using tp7m_oproj::Owners;
constexpr int kChunkRows = Owners::kRows / kOwnerChunks;                // 64
constexpr uint32_t kSourceBytes = uint32_t(kRecs) * 16u;                // 176
constexpr uint32_t kTaskStageBytes = uint32_t(kSources) * kSourceBytes; // 1,232
constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;                   // 36
// a worker's slab: per warp the staged RS records its 32-row group needs (warp w holds the group
// grp = w & 1 of task w >> 1 and polls records rec0 .. rec0 + 5 of the seven sources itself, rec0 =
// 32 grp / 6, staged in its own region [source][6 records][16 B]; the all-gather records leave from
// the warps' registers, so no stream is staged)
constexpr int kWarpRecs = 6; // RS records of a 32-row group (rows 32 grp .. + 31)
constexpr int kWarpPolls = kSources * kWarpRecs;                 // 42
constexpr uint32_t kWarpStageBytes = uint32_t(kWarpPolls) * 16u; // 672
static_assert((31 / kAttnRsRecElems) - 0 + 1 == kWarpRecs &&
                  (63 / kAttnRsRecElems) - (32 / kAttnRsRecElems) + 1 == kWarpRecs,
              "a 32-row group's rows lie in six RS records");
__host__ __device__ constexpr uint32_t slab_bytes(int tasks) {
  return uint32_t(2 * tasks) * kWarpStageBytes;
}
constexpr uint32_t kOwnerProdSlabBytes = slab_bytes(tp7m_oproj::kOwnerProdTasks); // 2,688
constexpr uint32_t kOwnerConsSlabBytes = slab_bytes(tp7m_oproj::kOwnerConsTasks); // 5,376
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

struct OwnerArgs {
  uint8_t *const *peers;   // the eight ranks' main IA arenas (MegaArgs::result_peers)
  __nv_bfloat16 *attn_out; // [N][kH]: this rank's rows Owners::row0(rank) .. + 1023
  int rank;                // the owner (1..7)
  int n_tokens;
  uint32_t epoch; // the slot epoch after the entry advance: record tags, inbox banks
};
__device__ __forceinline__ OwnerArgs owner_args(const MegaArgs &am, int n_tokens, uint32_t epoch) {
  return OwnerArgs{am.result_peers, am.attn_out, am.rank, n_tokens, epoch};
}

// The RS record loads of one worker round: warp w (thread t / 32) of the worker holds the 32-row
// group grp = w & 1 of the round's task g = w >> 1 (G x 64 = the worker's threads, static_assert
// below) and loads exactly the records its rows need, records rec0 .. rec0 + 5 (rec0 = 32 grp / 6)
// of the seven sources (42 per warp: lane l the polls l and l + 32 < 42; the record holding rows 30
// .. 35 is loaded by both warps of a task), staged in the warp's own slab region.
template <int kThreads, int G> struct RoundRecs {
  static constexpr int kIters = (kWarpPolls + 31) / 32;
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
  static_assert(G * kChunkRows == kThreads && kChunkRows == 64,
                "one row per thread; a warp holds one 32-row group of one task");
  const int w = t >> 5, lane = t & 31, g = w >> 1, grp = w & 1, rec0 = (32 * grp) / kAttnRsRecElems;
  const uint32_t wstage = stage_s + uint32_t(w) * kWarpStageBytes;
  rc.pending = 0u;
#pragma unroll
  for (int it = 0; it < RoundRecs<kThreads, G>::kIters; ++it) {
    const int i = lane + 32 * it;
    rc.src[it] = arena;
    rc.dst[it] = wstage;
    rc.lo[it] = 0u;
    rc.hi[it] = 0u;
    if (g < nvalid && i < kWarpPolls) {
      const int sr = i / kWarpRecs, r = i - sr * kWarpRecs;
      const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      rc.src[it] = arena + Owners::inbox1_off(epoch, 1 + sr, cprime, tok, rec0 + r);
      rc.dst[it] = wstage + uint32_t(i) * 16u;
      ld_rec(rc.src[it], rc.lo[it], rc.hi[it]);
      rc.pending |= 1u << it;
    }
  }
}
// The tasks k0 .. k0 + nvalid - 1 (<= G) of the round on kThreads threads (t = the thread's index,
// sync = their barrier). Every call of this instance has at most owner_tasks(kNMax) = 512 tasks,
// fewer than the kOwnerRoundSlots = 888 slots of one round (static_assert), so a worker runs one
// round: its slot's tasks.
constexpr bool kOneRound =
    tp7m_oproj::owner_tasks(tp7m_policy::kNMax) <= tp7m_oproj::kOwnerRoundSlots;
static_assert(kOneRound, "one OWNER round per call at every N of the instance");
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_round(const OwnerArgs &a, int k0, int nvalid, uint8_t *slab,
                                            int t, Sync sync, RoundRecs<kThreads, G> &rc) {
  constexpr int kIters = RoundRecs<kThreads, G>::kIters;
  const uint32_t stage_s = smem_u32(slab);
  // The round's sum / publish code runs twice from one loop body (#pragma unroll 1, so both passes
  // execute the same instructions): pass 0 is dry (no global access: no attn_out store, no
  // all-gather record store; it reads only this warp's own slab region, whose bytes it does not
  // use) and runs while the round's RS record loads are in flight, so that these instructions are
  // in the SM's instruction cache when pass 1, the real one after the polls and the worker barrier,
  // runs at the end of the call's critical path (each once-executed instruction otherwise costs a
  // cold instruction fetch there). The __syncwarp after the sums orders pass 0's slab reads before
  // pass 1's staging stores of the same warp region; pass 1 alone makes the polls, the worker
  // barrier, the stores and the publication.
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool real = pass == 1;
    if (real) {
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
        // records of other ranks still in flight: the next poll round at once (each round waits for
        // its loads)
      }
      // the worker barrier: every warp's staged records before the row sums, so the round's warps
      // sum and publish together
      sync();
    }
    // the rows: one row per thread (task g = t / 64, row = t % 64: each warp holds one 32-row group
    // of one task), summed over the seven sources in source order (((0 + r1) + r2) + ..) from the
    // warp's staged records, the rank's attn_out row, then the group's all-gather records straight
    // from the warp's registers (the group stream's 18 words by two shuffles, each record's three
    // words by three more). attn_out is written before the all-gather records that publish it
    // (publication order: every lane's row store precedes the warp barrier, the warp's record
    // stores follow it)
    const int g = t / kChunkRows, row = t - g * kChunkRows, lane = t & 31, grp = row >> 5;
    const bool live = g < nvalid; // warp-uniform: a task is two whole warps
    const int task = k0 + g, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
    uint32_t b = 0u;
    if (live) {
      const int rec = row / kAttnRsRecElems, j = row - rec * kAttnRsRecElems;
      const int r = rec - (32 * grp) / kAttnRsRecElems;
      const uint32_t base =
          stage_s + uint32_t(t >> 5) * kWarpStageBytes + uint32_t(r * 16 + (j >> 1) * 4);
      float acc = 0.f;
#pragma unroll
      for (int sr = 0; sr < kSources; ++sr) {
        const uint32_t w = lds_u32(base + uint32_t(sr) * uint32_t(kWarpRecs) * 16u);
        acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
      }
      b = f32_to_bf16_bits(acc);
      if (real)
        reinterpret_cast<uint16_t *>(a.attn_out)[size_t(tok) * kH + size_t(Owners::row0(a.rank)) +
                                                 size_t(cprime) * kChunkRows + row] = uint16_t(b);
    }
    __syncwarp();
    if (live) {
      // stream word w of the group (w < 18): halfs 2 w, 2 w + 1 = rows 32 grp + 2 w, + 1 (halfs 32
      // .. 35 are zero)
      const uint32_t lo = __shfl_sync(0xffffffffu, b, (2 * lane) & 31),
                     hi = __shfl_sync(0xffffffffu, b, (2 * lane + 1) & 31);
      const uint32_t word = lane < 16 ? (lo | (hi << 16)) : 0u;
      // record s = 6 remote + part (< 6 kWorld): destination remote (0..6 the other ranks in rank
      // order, 7 = this rank), words 3 part .. 3 part + 2 of the stream
#pragma unroll
      for (int it = 0; it < (kWorld * kAgRecPerGroup + 31) / 32; ++it) {
        const int s2 = lane + 32 * it;
        const bool ok = s2 < kWorld * kAgRecPerGroup;
        const int remote = s2 / kAgRecPerGroup, part = ok ? s2 - remote * kAgRecPerGroup : 0;
        const uint32_t w0 = __shfl_sync(0xffffffffu, word, 3 * part),
                       w1 = __shfl_sync(0xffffffffu, word, 3 * part + 1),
                       w2 = __shfl_sync(0xffffffffu, word, 3 * part + 2);
        if (ok && real) {
          const int peer = remote == kWorld - 1 ? a.rank : remote + int(remote >= a.rank);
          st_rec(a.peers[peer] + Owners::inbox2_off(a.epoch, a.rank, tok,
                                                    (cprime * 2 + grp) * kAgRecPerGroup + part),
                 w0, w1, w2, a.epoch);
        }
      }
      // No async-proxy fence after these stores: attn_out and the all-gather records have no reader
      // in this call and no release of this call publishes them; the records are self-validating
      // (word 3 = the slot epoch) and the successor kernel reads attn_out after its grid dependency
      // wait
    }
  }
}
// The round of one worker (first slot slot0, G tasks): the slot's tasks (kOneRound; a slot past
// the call's tasks has none).
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_worker(const OwnerArgs &a, int slot0, uint8_t *slab, int t,
                                             Sync sync) {
  const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
  const auto count = [&](int k) { return k < tasks ? (tasks - k < G ? tasks - k : G) : 0; };
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  if (slot0 < tasks)
    round_issue<kThreads, G>(a.peers[a.rank], a.epoch, slot0, count(slot0), smem_u32(slab), t, rc);
  if (slot0 < tasks)
    owner_round<kThreads, G>(a, slot0, count(slot0), slab, t, sync, rc);
}
struct ProducerSync {
  __device__ __forceinline__ void operator()() const { producer_sync(); }
};
struct ConsumerSync {
  __device__ __forceinline__ void operator()() const { consumer_sync(); }
};
// The CTA's producer worker (all 128 producer threads, ptid = 0..127), at its slot of the early
// order (every N of the instance: ia_tp7m_oproj_plan.h owner_kh0_last, static_assert there).
__device__ __forceinline__ void owner_run_producers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int ptid) {
  owner_worker<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(
      a, tp7m_oproj::owner_prod_slot0_early(cta), slab, ptid, ProducerSync{});
}
// The CTA's consumer worker (all 256 consumer threads, tid = 0..255), at its slot of the early
// order.
__device__ __forceinline__ void owner_run_consumers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int tid) {
  owner_worker<kConsumerThreads, tp7m_oproj::kOwnerConsTasks>(
      a, tp7m_oproj::owner_cons_slot0_early(cta), slab, tid, ConsumerSync{});
}

} // namespace tp7m_owner
} // namespace m3ia
