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
//   - the chunk's two 32-row groups (2 cprime, 2 cprime + 1) published as all-gather records to the
//     eight ranks' inbox2 (Owners::inbox2_off(epoch, owner = rank, token, 6 group + part), part < 6
//     = halfs 6 part .. 6 part + 5 of the 36-half group stream: 32 rows, then 4 zero halfs; word 3
//     = the slot epoch). Destination order of a CTA's publish loop: k = 0..7 -> rank (rank + cta +
//     k) mod 8 (every destination exactly once; the rotation by rank and CTA spreads each moment's
//     records over all eight ranks' inboxes instead of every source and CTA writing rank 0's, then
//     rank 1's, .. at the same time).
// Workers (ia_tp7m_oproj_plan.h): one worker per CTA, all 384 threads; at N > 74 (B 10 .. 16) one
// round of balanced runs: ceil(16 N / 148) consecutive tasks per CTA, rounded up to an even count
// (run boundaries on 128-B lines of the all-gather token block), which may cross a token boundary
// (owner_run_cta); at N <= 74 (B 9) its tasks are one half-token run (owner_worker: the 8
// consecutive chunks 8 h .. 8 h + 7 of one token, h < 2), so that its all-gather records per
// destination are one contiguous run of 96 records (1,536 B; inbox2 is token-major); the 2 N <= 148
// runs of that one round (rounds of 74 tokens x 2 halves) on CTAs 0 .. 2 N - 1. Every call is one
// OWNER round per CTA: the run form is the N rule N <= 74 (2 N half-token runs fit the grid) / N >
// 74 (balanced runs), a function of N only. Fewer, longer NVLink writes per destination than
// shorter token-aligned runs for the same bytes. owner_run_cta describes the run layout of both
// forms. A task's records, sum and stores depend on the task alone.
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ kh = 0 units,
// which never wait for an OWNER task. In the layer kernel the worker starts after the CTA barrier
// that follows the CTA's OPROJ units (attention_body); its barriers are CTA barriers (every thread
// of the CTA runs it, the same rounds: the run count depends on the CTA and N only). Slab (16-B
// aligned shared memory, caller's choice): slab_bytes(G) of the run form (kOwnerConsSlabBytes =
// 11,008 B at N <= 74, slab_bytes(10 / 14) = 13,760 / 19,264 B at N > 74), which may reuse the
// units' B stages (the default: op scratch offset 0).
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_owner {

using tp7m_oproj::kOwnerChunks;
using tp7m_oproj::Owners;
constexpr int kSources = kWorld - 1;          // ranks 1..7
constexpr unsigned kOwnerPollBackoffNs = 32u; // owner_round's poll back-off (<= 50 ns)
constexpr int kRecs = kAttnRsRecPerTok;
constexpr int kChunkRows = Owners::kRows / kOwnerChunks;                  // 64
constexpr uint32_t kSourceBytes = uint32_t(kRecs) * 16u;                  // 176
constexpr uint32_t kTaskStageBytes = uint32_t(kSources) * kSourceBytes;   // 1,232
constexpr int kStreamHalfs = kAgGroupStreamBytes / 2;                     // 36
constexpr uint32_t kTaskStreamBytes = 2u * uint32_t(kAgGroupStreamBytes); // 144
__host__ __device__ constexpr uint32_t slab_bytes(int tasks) {
  return uint32_t(tasks) * (kTaskStageBytes + kTaskStreamBytes);
}
constexpr uint32_t kOwnerConsSlabBytes = slab_bytes(tp7m_oproj::kOwnerRunChunks); // 11,008
static_assert(kOwnerChunks == Owners::kChunks && kChunkRows == 64 && kRecs == 11 &&
                  kAttnRsRecElems == 6 && kStreamHalfs == 36 && kAgRecPerGroup == 6 &&
                  kAgGroupStreamBytes == 6 * kAttnRsRecElems * 2 &&
                  Owners::kGroups == 2 * kOwnerChunks &&
                  Owners::kAgRecPerTok == Owners::kGroups * kAgRecPerGroup &&
                  kTaskStageBytes % 16 == 0 && slab_bytes(1) % 16 == 0,
              "OWNER geometry: 64-row chunks of 11 records, two 32-row groups of 6 AG records");
static_assert(kOwnerConsSlabBytes <= unit_geom::kBStageEnd,
              "the default slab: the worker in the B stages");

struct OwnerArgs {
  uint8_t *const *peers;   // the eight ranks' main IA arenas (MegaArgs::result_peers)
  __nv_bfloat16 *attn_out; // [N][kH]: this rank's rows Owners::row0(rank) .. + 1023
  int rank;                // the owner (1..7)
  int n_tokens;
  uint32_t epoch; // the slot epoch after the entry advance: record tags, inbox banks
  int rot; // the CTA's destination rotation (rank + cta) mod 8 of the all-gather publish order
};
__device__ __forceinline__ OwnerArgs owner_args(const MegaArgs &am, int n_tokens, uint32_t epoch,
                                                int cta) {
  return OwnerArgs{am.result_peers, am.attn_out, am.rank,
                   n_tokens,        epoch,       (am.rank + cta) % kWorld};
}

// All-gather record i (< 6 kWorld) of group `group` of token tok: the k-th destination of the CTA's
// order, k = i / 6, is rank (rot + k) mod 8 (k = 0..7 visit every rank once, this one included),
// part = i % 6.
__device__ __forceinline__ void ag_publish_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok, int group, const uint16_t *stream, int i,
                                                 int rot) {
  const int k = i / kAgRecPerGroup, part = i - k * kAgRecPerGroup;
  const int peer = (rot + k) % kWorld;
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec(peers[peer] + Owners::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0],
         w[1], w[2], epoch);
}

// The tasks of one round: slot g < na is task k0a + g, slot g >= na task k0b + g - na (owner_worker
// passes na = G: slot g is task k0a + g, the worker's run of consecutive chunks).
struct TaskMap {
  int k0a, na, k0b;
  __device__ __forceinline__ int task(int g) const { return g < na ? k0a + g : k0b + (g - na); }
};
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
__device__ __forceinline__ void round_issue(const uint8_t *arena, uint32_t epoch, TaskMap tm,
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
      const int task = tm.task(g), tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      rc.src[i] = arena + Owners::inbox1_off(epoch, 1 + sr, cprime, tok, rec);
      rc.dst[i] = stage_s + uint32_t(g) * kTaskStageBytes + uint32_t(sr) * kSourceBytes +
                  uint32_t(rec) * 16u;
      ld_rec(rc.src[i], rc.lo[i], rc.hi[i]);
      rc.pending |= 1u << i;
    }
  }
}
// The nvalid (<= G) tasks tm.task(0 .. nvalid - 1) of one round on kThreads threads (t = the
// thread's index, sync = their barrier); the next round's loads (tm_next, n_next; none for n_next =
// 0) go out once this round's records are staged.
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_round(const OwnerArgs &a, TaskMap tm, int nvalid,
                                            TaskMap tm_next, int n_next, uint8_t *slab, int t,
                                            Sync sync, RoundRecs<kThreads, G> &rc) {
  constexpr int kIters = RoundRecs<kThreads, G>::kIters;
  // destination k's 12 G records on the lanes of its own run of whole warps (kDstLanes = 12 G
  // rounded up to a multiple of 32): no warp's store instruction writes two peers' inboxes
  constexpr int kDstLanes = (2 * kAgRecPerGroup * G + 31) / 32 * 32;
  constexpr int kPubIters = (kWorld * kDstLanes + kThreads - 1) / kThreads;
  const uint8_t *arena = a.peers[a.rank];
  const uint32_t stage_s = smem_u32(slab);
  uint16_t *stream = reinterpret_cast<uint16_t *>(slab + uint32_t(G) * kTaskStageBytes);
  // The poll loop runs warp-uniformly (every lane until the warp's last record is staged) and each
  // warp sleeps kOwnerPollBackoffNs (32 ns: a poll back-off of at most 50 ns) between its poll
  // sweeps until the sweep in which any of its lanes first finds a record with the call's tag; from
  // then on it polls without a back-off. The CTAs that reach OWNER right after ITEM (the 36 without
  // an OPROJ unit, then the kh = 1 CTAs) would otherwise re-poll every record of their run for the
  // whole OPROJ phase, whose units are bound by the L2. Ordering and liveness: relaxed .sys loads,
  // each record validated by its own tag and staged once; the loop ends once every record of the
  // round is staged (the kh = 0 units that write them never wait for OWNER); the sleep only spaces
  // the sweeps before a warp's first record. The same at every N of the segment.
  bool seen = false;
#pragma unroll 1
  while (__any_sync(0xffffffffu, rc.pending != 0u)) {
    const uint32_t before = rc.pending;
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
    if (!seen) {
      seen = __any_sync(0xffffffffu, rc.pending != before);
      if (!seen)
        __nanosleep(kOwnerPollBackoffNs);
    }
  }
  if (n_next > 0)
    round_issue<kThreads, G>(arena, a.epoch, tm_next, n_next, stage_s, t, rc);
  sync();
  // (every instantiation: owner_worker's 8 slots at N <= 74, B 9; owner_one_run's 10 at N = 80,
  // 88 and 14 at N = 96 .. 128): one thread per row pair (rows 2 p, 2 p + 1 of a chunk: the two
  // bf16 halves of one staged record word, the lower row in the low half): per row the FP32 sum
  // over the sources in rank order from +0 and one bf16 rounding, the pair's stream halves and
  // attn_out rows as one 4-B store each (row 2 p even: 4-B aligned)
  constexpr int kPairIters = (G * kChunkRows / 2 + kThreads - 1) / kThreads;
#pragma unroll
  for (int i = 0; i < kPairIters; ++i) {
    const int q = t + i * kThreads;
    if (q < nvalid * (kChunkRows / 2)) {
      const int g = q / (kChunkRows / 2), row = 2 * (q - g * (kChunkRows / 2));
      const int task = tm.task(g), tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      const int rec = row / kAttnRsRecElems, j = row - rec * kAttnRsRecElems; // j even
      const uint32_t base =
          stage_s + uint32_t(g) * kTaskStageBytes + uint32_t(rec * 16 + (j >> 1) * 4);
      float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
      for (int sr = 0; sr < kSources; ++sr) {
        const uint32_t w = lds_u32(base + uint32_t(sr) * kSourceBytes);
        acc0 = __fadd_rn(acc0, bf16_lo(w));
        acc1 = __fadd_rn(acc1, bf16_hi(w));
      }
      const uint32_t b2 =
          uint32_t(f32_to_bf16_bits(acc0)) | (uint32_t(f32_to_bf16_bits(acc1)) << 16);
      const int grp = row >> 5, l = row & 31; // rows 2 p and 2 p + 1 lie in one 32-row group
      uint16_t *st = stream + g * 2 * kStreamHalfs + grp * kStreamHalfs;
      *reinterpret_cast<uint32_t *>(st + l) = b2;
      if (l < kStreamHalfs - 32) // the group's four zero halfs 32 .. 35 (rows l = 0, 2)
        *reinterpret_cast<uint32_t *>(st + 32 + l) = 0u;
      *reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(a.attn_out) + size_t(tok) * kH +
                                    size_t(Owners::row0(a.rank)) + size_t(cprime) * kChunkRows +
                                    row) = b2;
    }
  }
  sync();
#pragma unroll
  for (int i = 0; i < kPubIters; ++i) {
    const int idx = t + i * kThreads;
    const int per_dst = 2 * kAgRecPerGroup * nvalid;
    const int remote = idx / kDstLanes, rd = idx - remote * kDstLanes;
    if (remote < kWorld && rd < per_dst) {
      // destination-major: the 12 nvalid records one destination receives are consecutive lanes of
      // its warps
      const int g = rd / (2 * kAgRecPerGroup), rr = rd - g * (2 * kAgRecPerGroup);
      const int grp = rr / kAgRecPerGroup,
                ri = remote * kAgRecPerGroup + (rr - grp * kAgRecPerGroup);
      const int task = tm.task(g), tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
      ag_publish_group(a.peers, a.rank, a.epoch, tok, cprime * 2 + grp,
                       stream + g * 2 * kStreamHalfs + grp * kStreamHalfs, ri, a.rot);
    }
  }
  // the next round's staging stores (its polling loop) follow this round's second barrier, after
  // which no thread reads this round's staging (this round's sum precedes it); its stream stores
  // follow its own first barrier, which every thread reaches only after this round's publish (the
  // reader of this round's streams)
}
// The half-token worker of the CTA, called only at N <= kOwnerRoundTokens = 74 (B = 9;
// owner_run_cta below): one round. Run i = cta: the worker of CTA i < 148 takes token i / 2, chunks
// 8 (i % 2) .. 8 (i % 2) + 7, when that token is below N: every (token, chunk) of the call exactly
// once. N = 80 .. 128 run owner_one_run instead. kRoundTokens: the tokens of the round (a template
// value; its one instantiation is kOwnerRoundTokens = 74, so that the round's 2 x 74 half-token
// runs fill at most the grid).
template <int kThreads, int G, int kRoundTokens, class Sync>
__device__ __forceinline__ void owner_worker(const OwnerArgs &a, int cta, uint8_t *slab, int t,
                                             Sync sync) {
  constexpr int kRuns = kRoundTokens * (kOwnerChunks / G);
  static_assert(kOwnerChunks % G == 0 && kRuns <= kGrid,
                "whole-token runs: every run of a round has a CTA");
  static_assert(slab_bytes(G) <= unit_geom::kBStageEnd, "the slab inside the B stages");
  const int i = cta, tok = i / (kOwnerChunks / G);
  if (i >= kRuns || tok >= a.n_tokens)
    return;
  const int first = tok * kOwnerChunks + G * (i % (kOwnerChunks / G));
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  round_issue<kThreads, G>(a.peers[a.rank], a.epoch, TaskMap{first, G, 0}, G, smem_u32(slab), t,
                           rc);
  owner_round<kThreads, G>(a, TaskMap{first, G, 0}, G, TaskMap{0, G, 0}, 0, slab, t, sync, rc);
}
struct CtaSync {
  __device__ __forceinline__ void operator()() const { __syncthreads(); }
};
// One run of cnt (<= G) consecutive tasks first .. first + cnt - 1 (one round; a run may cross a
// token boundary: every task carries its own token and chunk).
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_one_run(const OwnerArgs &a, int first, int cnt, uint8_t *slab,
                                              int t, Sync sync) {
  static_assert(slab_bytes(G) <= unit_geom::kBStageEnd, "the slab inside the B stages");
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  round_issue<kThreads, G>(a.peers[a.rank], a.epoch, TaskMap{first, G, 0}, cnt, smem_u32(slab), t,
                           rc);
  owner_round<kThreads, G>(a, TaskMap{first, G, 0}, cnt, TaskMap{0, G, 0}, 0, slab, t, sync, rc);
}
// The run length of the balanced form: ceil(16 N / kGrid) rounded up to an even count. An owner's
// 192 all-gather records of a token per destination are 3,072 B = 24 lines of 128 B (inbox2 owner
// blocks start on a line), a chunk's 12 records 192 B, so a run boundary at an even chunk is a line
// boundary: with an even length g every boundary (task k g, chunk k g mod 16) is an even chunk, and
// no two CTAs write parts of one line of a destination's inbox. The odd balanced lengths (9 at N =
// 80, 11 at N = 96, 13 at N = 112 and 120) put every other run boundary in the middle of a line.
// N = 80 .. 128: 10, 10, 12, 12, 14, 14, 14 tasks (R = ceil(16 N / g) <= kGrid runs since g >= the
// balanced length). Numerics-neutral (a task's values are its own).
__host__ __device__ constexpr int owner_run_len(int n) {
  return (kOwnerChunks * n + kGrid - 1) / kGrid + ((kOwnerChunks * n + kGrid - 1) / kGrid & 1);
}
// The largest run of the balanced form (N = kNMax: ceil(16 x 128 / 148) = 14).
constexpr int kOwnerRunMax = owner_run_len(tp7m_policy::kNMax);
static_assert(
    kOwnerRunMax == 14 && kOwnerRunMax <= kOwnerChunks && owner_run_len(80) == 10 &&
        owner_run_len(88) == 10 && owner_run_len(96) == 12 && owner_run_len(112) == 14 &&
        (kOwnerChunks * tp7m_policy::kNMax + kOwnerRunMax - 1) / kOwnerRunMax <= kGrid &&
        slab_bytes(kOwnerRunMax) <= unit_geom::kBStageEnd,
    "balanced OWNER runs of at most 14 tasks, even lengths, one round, the slab inside the B "
    "stages");
// runs of g <= 10 tasks (N = 80, 88) through a 10-slot instantiation: owner_round's loop trip
// counts follow the template G (the larger instantiation has 14 slots, for N = 96 .. 128).
constexpr int kOwnerRunMid = 10;
static_assert(kOwnerRunMid < kOwnerRunMax && slab_bytes(kOwnerRunMid) <= unit_geom::kBStageEnd,
              "two instantiations of the balanced run, the smaller one's slab inside the B stages");
// The CTA's worker (all 384 threads, tid = 0..383). Every thread of the CTA calls it (CTA barriers
// inside). N <= kOwnerRoundTokens (B = 9): half-token runs, one round of 2 N runs on CTAs
// 0 .. 2 N - 1. N > kOwnerRoundTokens (B = 10 .. 16), where half-token runs would need a second
// round (on CTAs 0 .. 2 (N - 74) - 1): one round of R = ceil(16 N / g) runs of g = owner_run_len(N)
// consecutive tasks (ceil(16 N / kGrid) rounded up to an even count: 10 .. 14; the last run
// possibly shorter), so that no CTA holds more than g tasks. The runs go in reverse task order (the
// latest tokens first: the second 64-token group of every kh = 0 unit's RS records) to the CTAs
// without a kh = 0 OPROJ unit (ia_tp7m_oproj_plan.h DefaultPlacement: 92 of them, ascending), then
// to the kh = 0 CTAs (ascending). Numerics-neutral (a task's values are its own); a function of N
// only (and of the placement, itself a function of N); the slab slab_bytes(14) = 19,264 B
// (slab_bytes(10) = 13,760 B for a run of at most 10 tasks: owner_one_run<kBlock, 10>) inside the
// B stages.
__device__ __forceinline__ void owner_run_cta(const OwnerArgs &a, int cta, uint8_t *slab, int tid) {
  const int n = a.n_tokens;
  if (n <= tp7m_oproj::kOwnerRoundTokens) {
    owner_worker<kBlock, tp7m_oproj::kOwnerRunChunks, tp7m_oproj::kOwnerRoundTokens>(
        a, cta, slab, tid, CtaSync{});
    return;
  }
  const int tasks = kOwnerChunks * n, g = owner_run_len(n), runs = (tasks + g - 1) / g;
  // the CTA's position: CTAs without a kh = 0 unit first (one-group placement: the kh = 0 units are
  // on CTAs 0 .. 55 - k1 and items .. items + k1 - 1)
  const int k1 = tp7m_oproj::DefaultPlacement::k1_of(n),
            items = tp7m_oproj::DefaultPlacement::items_of(n);
  const int lo = tp7m_oproj::kTiles - k1; // kh = 0 CTAs 0 .. lo - 1
  const bool kh0 = cta < lo || (cta >= items && cta < items + k1);
  const int below = min(cta, lo) + max(0, min(cta - items, k1)); // kh = 0 CTAs below cta
  const int non0 = kGrid - tp7m_oproj::kTiles;                   // CTAs without a kh = 0 unit (92)
  const int pos = kh0 ? non0 + below : cta - below;
  if (pos >= runs)
    return;
  const int first = (runs - 1 - pos) * g;
  if (g <= kOwnerRunMid) // the smaller instantiation that holds g tasks (a function of N only)
    owner_one_run<kBlock, kOwnerRunMid>(a, first, min(g, tasks - first), slab, tid, CtaSync{});
  else
    owner_one_run<kBlock, kOwnerRunMax>(a, first, min(g, tasks - first), slab, tid, CtaSync{});
}

} // namespace tp7m_owner
} // namespace m3ia
