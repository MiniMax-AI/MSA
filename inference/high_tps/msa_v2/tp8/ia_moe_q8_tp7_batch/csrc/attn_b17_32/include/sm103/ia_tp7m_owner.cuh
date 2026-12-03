#pragma once
// OWNER of the multi-request TP7 attention (ranks 1..7; the same arithmetic as rank0's OWNER in the
// index kernel): this rank's 896 rows of the layer's attention output. One task =
// (token, 64-row chunk cprime < 14), 14 N tasks per call:
//   - the 11 RS records of each of the seven attention ranks s = 1..7 at this rank's main IA arena
//     arena::inbox1_off(epoch, s, cprime, token, rec), polled until their tag is the slot epoch;
//   - every row summed over the sources in order from +0 (FP32 __fadd_rn: ((0 + r1) + r2) + ...
//     + r7; rank0 has no attention heads and is no source), one round to BF16;
//   - the BF16 rows into attn_out[token][896 rank + 64 cprime + row];
//   - the chunk's two 32-row groups (2 cprime, 2 cprime + 1) published as all-gather records to the
//     eight ranks' inbox2 (arena::inbox2_off(epoch, owner = rank, token, 6 group + part), part < 6
//     = halfs 6 part .. 6 part + 5 of the 36-half group stream: 32 rows, then 4 zero halfs; word 3
//     = the slot epoch; destination order remote 0..6 = the other ranks from rank + 1 on,
//     cyclically (rotated per rank, ag_publish_group), 7 = this rank).
// Workers (ia_tp7m_oproj_plan.h): per CTA a producer worker (the 128 producer threads,
// kOwnerProdTasks = 4 tasks per round) and a consumer worker (the 256 consumer threads). The wide
// calls N = 136 / 144: CTA c's 14 slots 14 c .. 14 c + 13, the producer worker's 4 first, the
// consumer worker's 10 (kOwnerConsTasksW below), one round of 2,072 slots >= 14 N. N > 144: for
// N <= 208 the producer workers take tasks 0 .. 1,775 in rounds of 592 and the consumer workers
// tasks 1,776 .. in ONE round of 8; for N > 208 (owner_big_split) the producer workers take tasks
// 0 .. 1,183 (two rounds), the consumer workers tasks 1,184 .. in ONE round of 16, the producer
// workers the tasks past that round (N = 256: 32) in one more (owner_run_producers /
// owner_run_consumers). A worker issues the record loads of its next round as soon as the current
// round's records are staged. A task's records, sum and stores depend on the task alone.
// Deadlock freedom: the tasks wait only for the RS records of the seven ranks' OPROJ units that
// send them: the kh = 0 units (every token of the calls N > kWRows; tokens 0 .. kWideSplit - 1 of
// the wide calls, N = 136 / 144) and the wide calls' kh = 1 units (tokens kWideSplit .. N - 1,
// ia_tp7m_oproj_phase.cuh oproj_opb_w: after the kh = 0 partner's epoch-tagged split record). None
// of these units waits for an OWNER task (a kh = 1 wide unit waits only for its kh = 0 partner's
// split record, which that unit publishes before its only wait, on its kh = 1 partner's per-tile
// pair tag; a kh = 0 unit waits only for that tag, which a kh = 1 unit publishes after its slice
// stores and before any wait). The first-round gate of the wide calls (owner_first_round_gate: one
// RS record per source before the round's loads) waits for such records only. The producer worker
// of a CTA starts once its producer warps issued every OPROJ page of the CTA (the consumers' units
// need nothing more from them); the consumer worker starts after the CTA's OPROJ units. Slabs (16-B
// aligned shared memory, caller's choice): the producer worker's kOwnerProdSlabBytes may not
// overlap any shared memory the CTA's consumers use until their OPROJ units ended (e.g. the op
// scratch above the unit staging, unit_geom::kScratchEnd .. kOpScratchBytes); the consumer worker's
// kOwnerConsSlabBytes may reuse the units' B stages (the default: op scratch offset 0).
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"

#include "ia_attn_unit.cuh" // attn::unit::wide_call
#include "ia_tp7m_oproj_plan.h"

namespace m3ia {
namespace tp7m_owner {

using tp7m_oproj::kOwnerChunks;
constexpr int kSources = kWorld - 1;          // ranks 1..7
constexpr int kGridOwner = tp7m_oproj::kGrid; // the OWNER workers per kind: one per CTA
static_assert(kGridOwner * (tp7m_oproj::kOwnerProdTasks + tp7m_oproj::kOwnerConsTasks) ==
                  tp7m_oproj::kOwnerRoundSlots,
              "the producer and consumer slots of a round tile the grid");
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
constexpr uint32_t kOwnerProdSlabBytes = slab_bytes(tp7m_oproj::kOwnerProdTasks); // 5,504 (4 tasks)
// N > 208 (owner_big_split; N = 216 .. 256 of this segment): the producer workers' first range is
// [0, kOwnerProdFirst) = two rounds of kGrid kOwnerProdTasks: the producer workers start after
// their CTA's last OPROJ copies, at the end of the last group's units, so their rounds would run
// behind that group's critical work. The consumer workers' one round takes kOwnerConsTasksBig = 16
// tasks each from kOwnerProdFirst on (2,368 slots), the producer workers the rest (N = 256: 32
// tasks) in one more round of 592. N <= 208 runs the small split: the producers [0, 1,776) in
// three rounds, the consumers one round of 8 (14 N - 1,776 <= 1,136 <= 1,184 = kGrid x 8 tasks);
// there the consumers' round is the critical one. The threshold is the capacity argument itself:
// the small split runs while the consumers' one round of 8 holds the tasks past the producers'
// 1,776, i.e. 14 N - 1,776 <= 1,184 <=> N <= 211, so N <= 208 (B <= 26); from N = 216 (B = 27) on
// it would need a ninth task per consumer worker, which the big split avoids. Every task exactly
// once for every N: [0, 1,184), [1,184, 3,552) and [3,552, 14 N) tile [0, 14 N) for N = 216 .. 256.
constexpr int kOwnerProdFirst = 2 * kGridOwner * tp7m_oproj::kOwnerProdTasks; // 1,184
constexpr int kOwnerConsTasksBig = 16;
constexpr uint32_t kOwnerConsBigSlabBytes = slab_bytes(kOwnerConsTasksBig); // 22,016
static_assert(kOwnerConsBigSlabBytes <= unit_geom::kBStageEnd,
              "the consumers' 16-task slab inside the B stages");
__host__ __device__ constexpr bool owner_big_split(int n) { return n > 208; }
static_assert(
    14 * 208 <= tp7m_oproj::kOwnerRoundSlots + kGridOwner * tp7m_oproj::kOwnerConsTasks &&
        14 * 216 > tp7m_oproj::kOwnerRoundSlots + kGridOwner * tp7m_oproj::kOwnerConsTasks &&
        14 * 216 > kOwnerProdFirst &&
        14 * 256 <= kOwnerProdFirst + kGridOwner * kOwnerConsTasksBig +
                        kGridOwner * tp7m_oproj::kOwnerProdTasks,
    "OWNER ranges: N <= 208: the producers take [0, 1,776) in three rounds and the consumers' one "
    "round of 8 per CTA holds the remaining 14 N - 1,776; N = 216 is the first N it cannot hold; "
    "N = 216 .. 256 tile with two producer rounds, one consumer round of 16 and one more producer "
    "round");
constexpr uint32_t kOwnerConsSlabBytes =
    slab_bytes(tp7m_oproj::kOwnerConsTasks); // 11,008 (8 tasks)
// The wide calls (N = 136 / 144): the consumer worker takes kOwnerConsTasksW = 10 tasks per round
// and a CTA's round slots are kOwnerCtaSlotsW = 14 (4 producer + 10 consumer), so the round's 2,072
// slots hold every one of the 14 N tasks: one round on every worker. The consumer slab (13,760 B)
// lies in the wide units' B stages (op scratch [0, 73,728), free after the CTA's OPROJ unit and the
// CTA barrier that ends the wide OPROJ phase).
constexpr int kOwnerConsTasksW = 10;
constexpr int kOwnerCtaSlotsW = tp7m_oproj::kOwnerProdTasks + kOwnerConsTasksW;
constexpr int kOwnerRoundSlotsW = kGridOwner * kOwnerCtaSlotsW;
static_assert(kOwnerRoundSlotsW >= 14 * 144 && slab_bytes(kOwnerConsTasksW) <= 2u * 36864u &&
                  slab_bytes(kOwnerConsTasksW) <= unit_geom::kBStageEnd,
              "wide calls: one OWNER round holds 14 N tasks for N <= 144; the consumer slab inside "
              "the wide B stages");
static_assert(kOwnerProdSlabBytes == 5504u && kOwnerConsSlabBytes == 11008u,
              "the slab sizes the comments state");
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

// All-gather record i (< 6 kWorld) of group `group` of token tok: destination remote = i / 6 (peer
// (rank + 1 + remote) mod kWorld: 0..6 the other ranks from rank + 1 on, cyclically, 7 = this rank;
// the rotation gives the ranks' destination-major publish loops different first destinations),
// part = i % 6.
static_assert((kWorld & (kWorld - 1)) == 0, "the rotated destination order masks with kWorld - 1");
__device__ __forceinline__ void ag_publish_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok, int group, const uint16_t *stream,
                                                 int i) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = (rank + 1 + remote) & (kWorld - 1);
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
  const uint64_t pol = l2_evict_first(); // the RS records are read once in the call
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
      // evict-first: the RS record is read once in the call (staged below once its tag is the
      // epoch)
      ld_rec_hint(rc.src[i], rc.lo[i], rc.hi[i], pol);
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
  const uint64_t pol =
      l2_evict_first(); // the re-polls of the round's RS records: evict-first as their first load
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
          ld_rec_hint(rc.src[i], rc.lo[i], rc.hi[i], pol);
        }
      }
    }
    // no back-off between the passes: each pass re-loads every pending record (one round trip), and
    // a sleep only delays the detection of the last records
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
  // remote = idx / per_dst by one multiply-shift with the round's reciprocal m = ceil(2^20 /
  // per_dst) (one division per round instead of one per record): exact for idx < 96 nvalid <= 96 G,
  // per_dst = 12 nvalid (the error bound (per_dst - 1) idx < 2^20 holds for G <= 16; checked
  // offline for every G, nvalid and idx), so the same remote and the same records as the division
  static_assert(G * kPubsPerTask * (2 * kAgRecPerGroup * G - 1) < (1 << 20) &&
                    G * kPubsPerTask < (1 << 11),
                "the publish loop's reciprocal division is exact");
  const int per_dst = 2 * kAgRecPerGroup * nvalid;
  const uint32_t pub_m = ((1u << 20) + uint32_t(per_dst) - 1u) / uint32_t(per_dst);
#pragma unroll
  for (int i = 0; i < kPubIters; ++i) {
    const int idx = t + i * kThreads;
    if (idx < nvalid * kPubsPerTask) {
      // destination-major: the 12 nvalid records one destination receives are consecutive lanes
      const int remote = int((uint32_t(idx) * pub_m) >> 20), rd = idx - remote * per_dst,
                g = rd / (2 * kAgRecPerGroup), rr = rd - g * (2 * kAgRecPerGroup);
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
// The first-round gate of a worker in a wide call (N = 136 / 144). There every RS record of the
// call comes from the seven ranks' wide OPROJ units (the kh = 0 units for tokens 0 .. kWideSplit -
// 1, the kh = 1 units for tokens kWideSplit .. N - 1, ia_tp7m_oproj_phase.cuh oproj_opb_w), which
// all finish at the end of OPROJ (one unit per (tile, kh) over all N tokens), so a worker that
// starts right after its CTA's unit would load and re-poll the 77 records of each of its tasks
// while those units still run their pair adds and RS stores. Before its first round, threads 0..6
// of the worker each poll one record, the last record (rec 10) of the round's last task from source
// rank 1 + t, at a 32 ns interval; then the worker's barrier; then the round's loads and polls
// (round_issue, owner_round). Throttle only: every record is validated by its own tag; the wait
// reads existing records and is satisfied by the seven ranks' wide units of this call (the record's
// sender: kh = 0 or kh = 1 by its token), which never wait for an OWNER task (live at every N: a kh
// = 1 wide unit waits only for its partner's split record, published before that partner's only
// wait). Not used for N > kWRows, where the OWNER rounds are on the critical path (records of
// earlier token groups arrive early) and a worker's first records are usually ready when it starts.
template <class Sync>
__device__ __forceinline__ void owner_first_round_gate(const OwnerArgs &a, int k0, int nvalid,
                                                       int t, Sync sync) {
  if (t < kSources) {
    const int task = k0 + nvalid - 1, tok = task / kOwnerChunks, cprime = task - tok * kOwnerChunks;
    const uint8_t *p = a.peers[a.rank] + arena::inbox1_off(a.epoch, 1 + t, cprime, tok, kRecs - 1);
    uint64_t lo, hi;
    ld_rec(p, lo, hi);
    while (uint32_t(hi >> 32) != a.epoch) {
      __nanosleep(32);
      ld_rec(p, lo, hi);
    }
  }
  sync();
}
// The rounds of one worker: round r takes the G tasks from first + r stride on, below end. N >
// kWRows (two token groups; the later group's RS records come at the end of OPROJ): the producer
// workers, which start once their CTA's OPROJ pages are issued, take tasks [0, P) in rounds of
// kGrid kOwnerProdTasks = 592 slots (task 4 cta + 592 r + i), P = kOwnerRoundSlots = 1,776
// (N <= 208) or kOwnerProdFirst = 1,184 (N > 208, owner_big_split); the consumer workers, which
// start after their CTA's OPROJ units, take ONE round of the tasks from P: G_c = 8 tasks each
// (N <= 208: 1,184 slots, task 1,776 + 8 cta + i, 14 N - 1,776 <= 1,136) or 16 (N > 208: 2,368
// slots, task 1,184 + 16 cta + i); the producer workers then take the tasks [P + 148 G_c, 14 N)
// (N = 256: 32) in rounds of 592 (task P + 148 G_c + 4 cta + 592 r + i). Every task once (the three
// ranges tile [0, 14 N)), with its own loads, sums, stores and AG records whichever worker runs
// it. N <= kWRows (the wide calls): one round of kOwnerCtaSlotsW CTA-major slots per CTA
// (owner_run_producers / owner_run_consumers).
template <int kThreads, int G, class Sync>
__device__ __forceinline__ void owner_worker_range(const OwnerArgs &a, int first, int stride,
                                                   int end, uint8_t *slab, int t, Sync sync) {
  const auto count = [&](int k) { return k < end ? (end - k < G ? end - k : G) : 0; };
  RoundRecs<kThreads, G> rc;
  rc.pending = 0u;
  if (first < end && attn::unit::wide_call(a.n_tokens)) // wide calls: the first-round gate
    owner_first_round_gate(a, first, count(first), t, sync);
  if (first < end)
    round_issue<kThreads, G>(a.peers[a.rank], a.epoch, first, count(first), smem_u32(slab), t, rc);
#pragma unroll 1
  for (int k = first; k < end; k += stride)
    owner_round<kThreads, G>(a, k, count(k), k + stride, count(k + stride), slab, t, sync, rc);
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
  if (!attn::unit::wide_call(
          a.n_tokens)) { // N > kWRows: the first range, then the tasks past the consumers' round
    const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
    // the producers' first range: [0, kOwnerProdFirst) (two rounds) when owner_big_split(N), else
    // [0, 1,776)
    const bool big = owner_big_split(a.n_tokens);
    const int first_end = big ? kOwnerProdFirst : tp7m_oproj::kOwnerRoundSlots;
    owner_worker_range<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(
        a, tp7m_oproj::kOwnerProdTasks * cta, kGridOwner * tp7m_oproj::kOwnerProdTasks,
        tasks < first_end ? tasks : first_end, slab, ptid, ProducerSync{});
    // then the tasks past the consumers' one round (big: kOwnerProdFirst + kGrid x 16 ..: 32 at N =
    // 256; else kOwnerRoundSlots + kGrid x 8 ..: none at N <= 208), in rounds of 592
    const int lo = big ? kOwnerProdFirst + kGridOwner * kOwnerConsTasksBig
                       : tp7m_oproj::kOwnerRoundSlots + kGridOwner * tp7m_oproj::kOwnerConsTasks;
    if (lo < tasks)
      owner_worker_range<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(
          a, lo + tp7m_oproj::kOwnerProdTasks * cta, kGridOwner * tp7m_oproj::kOwnerProdTasks,
          tasks, slab, ptid, ProducerSync{});
    return;
  }
  // wide calls: one round of kOwnerCtaSlotsW = 14 CTA-major slots per CTA (producer 14 cta .. + 3,
  // consumer 14 cta + 4 .. + 13): 2,072 >= 14 N for N = 136 / 144, so every task is in the first
  // round
  owner_worker_range<kProducerThreads, tp7m_oproj::kOwnerProdTasks>(
      a, kOwnerCtaSlotsW * cta, kOwnerRoundSlotsW, tp7m_oproj::owner_tasks(a.n_tokens), slab, ptid,
      ProducerSync{});
}
// The CTA's consumer worker (all 256 consumer threads, tid = 0..255).
__device__ __forceinline__ void owner_run_consumers(const OwnerArgs &a, int cta, uint8_t *slab,
                                                    int tid) {
  if (!attn::unit::wide_call(
          a.n_tokens)) { // N > kWRows: tasks 1,776 .. (owner_big_split: 1,184 ..)
    const int tasks = tp7m_oproj::owner_tasks(a.n_tokens);
    if (owner_big_split(a.n_tokens)) {
      // one round of kOwnerConsTasksBig = 16 tasks per consumer worker (tasks 1,184 + 16 cta + i),
      // the rest on the producer workers (owner_run_producers)
      const int hi = kOwnerProdFirst + kGridOwner * kOwnerConsTasksBig;
      owner_worker_range<kConsumerThreads, kOwnerConsTasksBig>(
          a, kOwnerProdFirst + kOwnerConsTasksBig * cta, kGridOwner * kOwnerConsTasksBig,
          tasks < hi ? tasks : hi, slab, tid, ConsumerSync{});
      return;
    }
    // N <= 208: one round of 8 tasks per consumer worker (tasks 1,776 + 8 cta + i; 14 N - 1,776 <=
    // 1,136 <= 1,184 slots); every task exactly once (the producers' [0, 1,776) and this round tile
    // [0, 14 N))
    owner_worker_range<kConsumerThreads, tp7m_oproj::kOwnerConsTasks>(
        a, tp7m_oproj::kOwnerRoundSlots + tp7m_oproj::kOwnerConsTasks * cta,
        kGridOwner * tp7m_oproj::kOwnerConsTasks, tasks, slab, tid, ConsumerSync{});
    return;
  }
  owner_worker_range<kConsumerThreads, kOwnerConsTasksW>( // wide calls: see owner_run_producers
      a, kOwnerCtaSlotsW * cta + tp7m_oproj::kOwnerProdTasks, kOwnerRoundSlotsW,
      tp7m_oproj::owner_tasks(a.n_tokens), slab, tid, ConsumerSync{});
}

} // namespace tp7m_owner
} // namespace m3ia
