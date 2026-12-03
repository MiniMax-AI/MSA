#pragma once
// TOPK of the rank-0 multi-request index kernel: the 128 selected blocks of every token and their
// selection records to the seven attention ranks.
// Units (indexer_batch_shape.cuh topk_unit_decode, LPT request order, a request's streaming tokens
// first): per token t of request b with C = row_blocks(past_b, t) visible blocks
//   trivial   C <= 128: ids 0 .. C - 1;
//   rank      128 < C <= kRankMaxBlocks: the rank select over the row's keys (topk_select_rank;
//             no histogram row);
//   compact   kRankMaxBlocks < C <= policy::kCompactMaxBlocks: the two-level radix select over
//             SCORE's coarse (key >> 24) and compact fine ((key >> 16) & 2047; bin b at word
//             indexer_batch_shape.cuh fine_word(b)) histograms of the row, the fine row re-counted
//             from the keys when two coarse digits alias in it, then the refinement over the keys;
//   quarter   the four units of the split policy: no call of this segment has them (kSegQuarter);
//   streaming C > policy::kCompactMaxBlocks: the long-history select over SCORE's group maxima
//             (one per 16 blocks), the full-row passes as its fallback.
// The selection arithmetic, the forced windows (force_begin / force_end) and the id order
// (ascending) are those of the single-request stack (topk_select, topk_select_streaming and their
// helpers, ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh, reproduced below); only the
// row addresses are per request: keys at the key region + key_prefix[b] + t * score_stride(past_b),
// histograms, group maxima, ids and lengths by token.
// Tickets: a worker takes ticket h = atomicAdd(head) (one atomic per claim, no retry); ticket h is
// unit h, which runs once its request's SCORE units are all stored (the request's SCORE ticket at
// its final count or its stamp_s = epoch; at once for a request without SCORE); until then the
// ticket is pending and the worker does other work (a late CTA spins). The ready-queue entries are
// not used (they stay zero); every unit of a call is claimed within the call. In a record call
// (indexer_batch_shape.cuh score_rec_call) a rank-select row's unit takes its keys from the key
// records SCORE stores beside the keys (indexer_batch_score.cuh readout; self-validating 16-B
// records tagged with the call's epoch and a NaN check word in the row's fine histogram words): it
// polls the records (rank_rec_key), then clears them. Every TOPK unit of every call is claimed from
// the ticketed queue (a ticket only for a claimable unit, topk_unit_ready); no unit is assigned to
// a CTA. A record request's units (topk_request_ready) are claimable once its SCORE units are all
// claimed; their records are polled until stored. So are the units of a request whose rows are all
// compact or streaming; each then waits for its request's SCORE completion (topk_request_wait)
// before it reads a row.
// Row clears: right after its select a unit clears the rows SCORE counted for its token (histograms
// of the counted tokens, group maxima of an any-long request: the select consumed them and the unit
// is their only reader), then stores the ids and the length.
// Publication: the token's unit (one per token: no quarter units in this segment) checks the seven
// ACKs (ACK == pub - 1), ranks the ids by (owner, slot) and stores the token's 23 records (tag pub)
// into every attention rank's selection region (a rank-select row ranks them from the select's
// per-warp ballots, topk_rank_publish; the other rows in topk_publish).
// Shared memory (op scratch): keys [0, 64 KiB), the histograms, ids and words of the select, the
// fine-row stage at 76 KiB (84 KiB in all); two mbarriers per CTA (fine row, key row) whose parity
// the caller carries across units. No SCORE bulk copy may be in flight into the op scratch while a
// unit runs.
#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "segment.h"

namespace m3idxb {
namespace topk {

using namespace m3idx; // the indexer primitives (barriers, bulk copies, loads, stores)
static_assert(m3ia::kWorld == 8, "eight ranks: rank0 and seven attention ranks");

constexpr unsigned kFull = 0xffffffffu;
constexpr int kMaxBlocks = 16384; // keys staged in shared memory (compact and quarter rows)
constexpr uint32_t kKeysOff = 0;
constexpr uint32_t kHistOff = kKeysOff + kMaxBlocks * 4;
constexpr uint32_t kWHistOff = kHistOff + 256 * 4;
constexpr uint32_t kIdsOff = kWHistOff + kConsumerWarps * 256 * 4;
constexpr uint32_t kMiscOff = kIdsOff + kTopK * 4;
constexpr uint32_t kScratchEnd = kMiscOff + 128;
// the rank select's bucket area (key staging area, above the publication scratch): bucket counts,
// in-warp suffix sums, warp words (minima, maxima, totals, list count), boundary list
constexpr uint32_t kRankBktOff = kKeysOff + 4096u;
constexpr uint32_t kRankSufOff = kRankBktOff + kConsumerThreads * 4;
constexpr uint32_t kRankWordsOff = kRankSufOff + kConsumerThreads * 4;
constexpr uint32_t kRankListOff = kRankWordsOff + 128u;
static_assert((kRankWordsOff + 2u * kConsumerWarps * 4u) % 16u == 0u && kConsumerWarps == 8,
              "the rank select's warp totals are two 16-B words");
// the eight warp totals of the select words (misc word 8 ..), the rank select's warp words and the
// rank publication's owner counts are read as 16-B words
static_assert((kMiscOff + 8u * 4u) % 16u == 0u && kRankWordsOff % 16u == 0u &&
                  kHistOff % 16u == 0u && kConsumerWarps == 8,
              "16-B aligned warp words");
constexpr uint32_t kFineCompactTokBytes = uint32_t(kFineCompactBins) * 4u;
constexpr uint32_t kFineStageOff = 76u * 1024u;
constexpr uint32_t kPublishOff = 0; // publication scratch: keys [128], counts [8], slots [132]
static_assert(kScratchEnd <= kFineStageOff && kFineStageOff % 1024u == 0u &&
                  kFineStageOff + kFineCompactTokBytes <= m3ia::kOpScratchBytes,
              "the select words and the fine stage fit the op scratch");
static_assert(policy::kCompactMaxBlocks <= kMaxBlocks && kMaxBlocks <= 64 * kConsumerThreads,
              "compact rows: 64-bit item masks");
static_assert(kIdxLongMinBlocks <= kMaxBlocks && kIdxLongMinBlocks == 8192 && kIdxSumBlocks == 16 &&
                  kFineCompactBins == 2048 && kTopkSplit == 4,
              "the single-request TOPK constants");

struct ForcePlan {
  int nb, ne;
  int forced;
  int rank;
  int select_forced;
};
__host__ __device__ inline ForcePlan force_plan(int count, int fb, int fe) {
  ForcePlan p;
  p.nb = imin(imax(fb, 0), count);
  p.ne = imax(count - imax(fe, 0), 0);
  if (p.ne < p.nb)
    p.ne = p.nb;
  p.forced = count - (p.ne - p.nb);
  p.select_forced = p.forced > kTopK;
  p.rank = p.select_forced ? kTopK : kTopK - p.forced;
  return p;
}
__host__ __device__ inline bool forced_id(int i, const ForcePlan &p) {
  return i < p.nb || i >= p.ne;
}
__host__ __device__ inline bool radix_member(int i, const ForcePlan &p) {
  return forced_id(i, p) == bool(p.select_forced);
}
__device__ __forceinline__ int warp_of(int tid) { return tid >> 5; }
__device__ __forceinline__ void fence_proxy_async_global() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// ---- select helpers (as in the single-request stack) ------------------------------------------
__device__ __forceinline__ uint32_t block_excl_sum(uint32_t v, uint32_t &total, uint32_t *wsum,
                                                   int lane, int warp) {
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  if (lane == 31)
    wsum[warp] = incl;
  consumer_sync();
  if (warp == 0) {
    const uint32_t ws = lane < kConsumerWarps ? wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int o = 1; o < kConsumerWarps; o <<= 1) {
      const uint32_t p = __shfl_up_sync(kFull, wi, o);
      if (lane >= o)
        wi += p;
    }
    if (lane < kConsumerWarps)
      wsum[lane] = wi - ws;
    if (lane == kConsumerWarps - 1)
      wsum[kConsumerWarps] = wi;
  }
  consumer_sync();
  total = wsum[kConsumerWarps];
  return wsum[warp] + incl - v;
}
__device__ __forceinline__ uint32_t block_excl_sum_u32(uint32_t v, uint32_t &total, uint32_t *wsum,
                                                       int lane, int warp) {
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  if (lane == 31)
    wsum[warp] = incl;
  consumer_sync();
  if (warp == 0) {
    const uint32_t ws = lane < kConsumerWarps ? wsum[lane] : 0u;
    uint32_t wi = ws;
#pragma unroll
    for (int o = 1; o < kConsumerWarps; o <<= 1) {
      const uint32_t p = __shfl_up_sync(kFull, wi, o);
      if (lane >= o)
        wi += p;
    }
    if (lane < kConsumerWarps)
      wsum[lane] = wi - ws;
    if (lane == kConsumerWarps - 1)
      wsum[kConsumerWarps] = wi;
  }
  consumer_sync();
  total = wsum[kConsumerWarps];
  return wsum[warp] + incl - v;
}

__device__ __forceinline__ void digit_select_warp(const int *hist, int rank, int &out_digit,
                                                  int &out_rank, int lane) {
  // the lane's eight bins 255 - 8 lane - j (j = 0 .. 7: the words 248 - 8 lane .. 255 - 8 lane) in
  // two 16-B shared loads (hist is 16-B aligned at every call: kHistOff or a fine-stage row,
  // static_asserts); the same counts in the same j order
  const int4 h0 = *reinterpret_cast<const int4 *>(hist + 248 - 8 * lane),
             h1 = *reinterpret_cast<const int4 *>(hist + 252 - 8 * lane);
  const int c[8] = {h1.w, h1.z, h1.y, h1.x, h0.w, h0.z, h0.y, h0.x};
  int tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    tot += c[j];
  int incl = tot;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  const int wl = __ffs(__ballot_sync(kFull, incl >= rank)) - 1;
  // every lane resolves the digit inside its own eight bins with its own counts (the steps the
  // selected lane's counts would take when broadcast one by one), then lane wl's digit and rank are
  // taken with two shuffles (not eight shuffles of lane wl's counts, a longer inlined copy; the
  // copy of the compact TOPK unit runs cold once per unit). The same values: lane wl's
  // r = rank - (incl - tot) and the same subtractions in j order; wl = -1 (no lane reaches rank)
  // reads lane 31 in both forms (the source lane is taken modulo 32)
  int r = rank - (incl - tot);
  int digit = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (digit < 0) {
      if (r <= c[j])
        digit = 255 - 8 * lane - j;
      else
        r -= c[j];
    }
  }
  out_digit = __shfl_sync(kFull, digit, wl);
  out_rank = __shfl_sync(kFull, r, wl);
}

__device__ __forceinline__ void digit_select_warp_coal_alias(const uint32_t *__restrict__ g,
                                                             int rank, int &out_digit,
                                                             int &out_rank, int &out_pop,
                                                             int &out_alias, int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = int(__ldcg(g + 32 * j + lane));
  int R[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    R[j] = __reduce_add_sync(kFull, v[j]);
  int jsel = 0, before = 0, rowcum = 0;
#pragma unroll
  for (int j = 7; j >= 0; --j) {
    if (rowcum < rank && rowcum + R[j] >= rank) {
      jsel = j;
      before = rowcum;
    }
    rowcum += R[j];
  }
  const int rprime = rank - before;
  int w = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    if (j == jsel)
      w = v[j];
  int suffix = w;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_down_sync(kFull, suffix, o);
    if (lane + o < 32)
      suffix += p;
  }
  const uint32_t hit = __ballot_sync(kFull, suffix >= rprime);
  const int lsel = 31 - __clz(hit);
  const int vsel = __shfl_sync(kFull, w, lsel);
  const int ssel = __shfl_sync(kFull, suffix, lsel);
  out_digit = 32 * jsel + lsel;
  out_rank = rprime - (ssel - vsel);
  out_pop = vsel;
  int same = 0;
  if ((lane & 7) == (out_digit & 7)) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      same += v[j];
  }
  out_alias = int(__reduce_add_sync(kFull, uint32_t(same))) - vsel;
}

__device__ __forceinline__ void topk_digit_hist(const uint32_t *row, int n, const ForcePlan &fp,
                                                int shift, uint32_t prefix, int *hist, int *whist,
                                                int tid, int lane, int warp) {
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  consumer_sync();
  int *wh = whist + warp * 256;
  const bool filter = shift < 24;
  if (n >= 4 * kConsumerThreads) {
    const int nvec = n >> 2;
#pragma unroll 1
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
      const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = 4 * vi + j;
        if (radix_member(i, fp)) {
          const uint32_t k = value[j];
          if (!filter || (k >> (shift + 8)) == prefix)
            atomicAdd(wh + int((k >> shift) & 255u), 1);
        }
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      if (radix_member(i, fp)) {
        const uint32_t k = row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      if (i < n && radix_member(i, fp)) {
        const uint32_t k = row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  }
  consumer_sync();
  int total = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total += whist[w * 256 + tid];
  hist[tid] = total;
  consumer_sync();
}

__device__ __forceinline__ void topk_select_digit(const int *hist, int rank, int shift, int *misc,
                                                  int lane, int warp) {
  if (warp == 0) {
    int d, r;
    digit_select_warp(hist, rank, d, r, lane);
    if (lane == 0) {
      misc[0] = (misc[0] << 8) | d;
      misc[1] = shift;
      misc[2] = r;
      misc[3] = hist[d];
    }
  }
  consumer_sync();
}

// topk_select_digit over fine group g (bins 256 g .. 256 g + 255, the coarse digit's low three
// bits) of a staged compact fine row, whose bins lie interleaved over the row
// (indexer_batch_shape.cuh fine_word): digit_select_warp's lane ranges (lane l: bins 255 - 8 l - j,
// j = 0 .. 7, of the group) with each count read at its interleaved word; the same counts in the
// same order, so the same digit, rank and population as a contiguous row. A digit of -1 (no lane
// reached the rank: no non-aliased row, whose group holds the coarse bin's whole population) reads
// its population at the group's bin 0
__device__ __forceinline__ void digit_select_warp_fine(const int *frow, int g, int rank,
                                                       int &out_digit, int &out_rank, int lane) {
  const uint32_t top = uint32_t(256 * g + 255 - 8 * lane);
  int c[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    c[j] = frow[fine_word(top - uint32_t(j))];
  int tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    tot += c[j];
  int incl = tot;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  const int wl = __ffs(__ballot_sync(kFull, incl >= rank)) - 1;
  int r = rank - (incl - tot);
  int digit = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (digit < 0) {
      if (r <= c[j])
        digit = 255 - 8 * lane - j;
      else
        r -= c[j];
    }
  }
  out_digit = __shfl_sync(kFull, digit, wl);
  out_rank = __shfl_sync(kFull, r, wl);
}
__device__ __forceinline__ void topk_select_digit_fine(const int *frow, int g, int rank, int *misc,
                                                       int lane, int warp) {
  if (warp == 0) {
    int d, r;
    digit_select_warp_fine(frow, g, rank, d, r, lane);
    if (lane == 0) {
      misc[0] = (misc[0] << 8) | d;
      misc[1] = 16;
      misc[2] = r;
      misc[3] = frow[fine_word(uint32_t(256 * g + (d < 0 ? 0 : d)))];
    }
  }
  consumer_sync();
}

__device__ __forceinline__ void topk_refine(const uint32_t *row, int n, const ForcePlan &fp,
                                            int *hist, int *whist, int *misc, int tid, int lane,
                                            int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    topk_digit_hist(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}

__device__ __forceinline__ void topk_classify(uint32_t key, uint32_t thr, int shift, bool &sure,
                                              bool &eq) {
  const uint32_t kp = key >> shift;
  sure = kp > thr;
  eq = kp == thr;
}

// Extended rows (C > policy::kCompactMaxBlocks), one CTA per token.
// SCORE counts no histogram, so the caller (topk_select_streaming) runs this listing pass
// (topk_stream_fast) only for a selection without ranked members (needed == 0: the bucket words are
// 0 / shift 16 / 0 / 0), and the group-maximum select (topk_stream_groupmax) for a ranked one. The
// listing pass appends, per warp over a contiguous range of ids and in id order, the ids that are
// surely selected (forced, or a 16-bit prefix above the bucket; bit 31 of the id word) and the
// bucket's members with their keys. Normally it reads the group maxima SCORE stored for every
// kIdxSumBlocks blocks (their first batch issued before the histogram selections) and loads only
// the groups whose maximum reaches the bucket or that touch the forced ranges; when a warp's group
// list overflows it streams the whole row instead (a group of four keys classified only when its
// largest key reaches the bucket). The bucket is refined in shared memory by the same 8-bit digit
// selections topk_refine makes over the row, the last digit's ties taken in id order, and the 128
// ids are placed in ascending id order by ballot scans: ids and order equal those of the full-row
// passes below, which stay the path when a warp's list overflows (or the listed counts disagree
// with the bucket words).
constexpr int kStreamLoads = 12;
constexpr int kSumLoads = 4;
constexpr int kGroupLoads = 4;
constexpr int kStreamCapW = 768;
constexpr int kGroupCapW = 448;
constexpr uint32_t kStreamListOff = 0;
constexpr uint32_t kStreamCntOff = kStreamListOff + uint32_t(kConsumerWarps) * kStreamCapW * 8u;
constexpr uint32_t kStreamGroupOff = kStreamCntOff + 64u * 4u;
constexpr uint32_t kStreamSelBit = 0x80000000u;
static_assert(kStreamGroupOff + uint32_t(kConsumerWarps) * kGroupCapW * 4u <= kHistOff,
              "streaming TopK lists fit below the TOPK histogram words");

__device__ __forceinline__ uint32_t stream_lanemask_lt() {
  uint32_t m;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
  return m;
}

// Lists the keys of ids i0 .. i0 + 3 (ids >= iend are skipped) behind the warp's earlier entries,
// lanes in id order (warp-collective).
__device__ __forceinline__ void stream_list_quad(const uint4 &kv, int i0, int iend,
                                                 const ForcePlan &fp, bool radix, uint32_t thr16,
                                                 uint2 *list, int &n, int &ns, int &nc, int lane) {
  const uint32_t key[4] = {kv.x, kv.y, kv.z, kv.w};
  uint32_t ms = 0u, mc = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    if (i < iend) {
      if (radix_member(i, fp)) {
        if (radix) {
          const uint32_t kp = key[j] >> 16;
          ms |= (kp > thr16 ? 1u : 0u) << j;
          mc |= (kp == thr16 ? 1u : 0u) << j;
        }
      } else if (!fp.select_forced) {
        ms |= 1u << j;
      }
    }
  }
  const uint32_t fm = ms | mc;
  const int c = __popc(fm);
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  int pos = n + incl - c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((fm >> j) & 1u) {
      if (pos < kStreamCapW)
        list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
      ++pos;
    }
  }
  n += __shfl_sync(kFull, incl, 31);
  ns += int(__reduce_add_sync(kFull, uint32_t(__popc(ms))));
  nc += int(__reduce_add_sync(kFull, uint32_t(__popc(mc))));
}

// Group-maximum words of the warp's range: [q0, q1) in uint4 units (four groups each).
struct StreamSumSeg {
  int ng, q0, q1;
};
__device__ __forceinline__ StreamSumSeg stream_sum_seg(int count, int warp) {
  StreamSumSeg g;
  g.ng = (count + kIdxSumBlocks - 1) / kIdxSumBlocks;
  const int nq = (g.ng + 3) >> 2;
  const int segq = ((nq + kConsumerWarps * 32 - 1) / (kConsumerWarps * 32)) * 32;
  g.q0 = warp * segq;
  g.q1 = min(g.q0 + segq, nq);
  return g;
}
__device__ __forceinline__ void stream_sum_prefetch(const uint32_t *__restrict__ sum,
                                                    const StreamSumSeg &g, int lane,
                                                    uint4 (&sv)[kSumLoads]) {
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
#pragma unroll
  for (int u = 0; u < kSumLoads; ++u) {
    const int q = g.q0 + 32 * u + lane;
    sv[u] = q < g.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
  }
}

// Listing from the group maxima: false (CTA-uniform) when a warp's group list overflows.
__device__ __forceinline__ bool stream_list_by_sum(const uint32_t *__restrict__ row,
                                                   const uint32_t *__restrict__ sum, int count,
                                                   const ForcePlan &fp, bool radix, uint32_t thr16,
                                                   uint8_t *scratch, const StreamSumSeg &gs,
                                                   uint4 (&sv)[kSumLoads], int &n, int &ns, int &nc,
                                                   int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *glist = reinterpret_cast<int *>(scratch + kStreamGroupOff) + warp * kGroupCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lo = thr16 << 16;
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  int nh = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
    uint4 nxt[kSumLoads];
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * (kSumLoads + u) + lane;
      nxt[u] = q < gs.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint32_t m[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit = q < gs.q1 && g < gs.ng &&
                         ((radix && m[j] >= lo) || e < fp.nb || e + kIdxSumBlocks - 1 >= fp.ne);
        hm |= (hit ? 1u : 0u) << j;
      }
      if (!__any_sync(kFull, hm != 0u))
        continue;
      const int c = __popc(hm);
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o)
          incl += t;
      }
      int pos = nh + incl - c;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((hm >> j) & 1u) {
          if (pos < kGroupCapW)
            glist[pos] = g0 + j;
          ++pos;
        }
      }
      nh += __shfl_sync(kFull, incl, 31);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = nxt[u];
  }
  if (lane == 0)
    cnt[5 * kConsumerWarps + warp] = nh;
  consumer_sync();
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    over = over || cnt[5 * kConsumerWarps + w] > kGroupCapW;
  if (over)
    return false;
  // The listed groups' keys, kIdxSumBlocks / 4 lanes per group, kGroupLoads groups per lane batch.
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  constexpr int kQuads = kIdxSumBlocks / 4;
  constexpr int kGroupsPerPass = 32 / kQuads;
#pragma unroll 1
  for (int it = 0; it < nh; it += kGroupsPerPass * kGroupLoads) {
    uint4 kv[kGroupLoads];
    int ia[kGroupLoads];
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u) {
      const int gi = it + kGroupsPerPass * u + lane / kQuads;
      kv[u] = make_uint4(0u, 0u, 0u, 0u);
      ia[u] = count;
      if (gi < nh) {
        const int i0 = glist[gi] * kIdxSumBlocks + 4 * (lane % kQuads);
        if (i0 < count) {
          ia[u] = i0;
          kv[u] = __ldcg(row4 + (i0 >> 2));
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u)
      stream_list_quad(kv[u], ia[u], count, fp, radix, thr16, list, n, ns, nc, lane);
  }
  return true;
}

// Listing from the whole row (the warp's contiguous range of uint4 words).
__device__ __forceinline__ void stream_list_by_row(const uint32_t *__restrict__ row, int count,
                                                   const ForcePlan &fp, bool radix, uint32_t thr16,
                                                   uint8_t *scratch, int &n, int &ns, int &nc,
                                                   int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  const uint32_t lo = thr16 << 16;
  const int nvec = (count + 3) >> 2;
  const int segv = ((nvec + kConsumerWarps * 32 - 1) / (kConsumerWarps * 32)) * 32;
  const int v0 = warp * segv;
  const int v1 = min(v0 + segv, nvec);
  const int iend = min(4 * v1, count);
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  uint4 cur[kStreamLoads];
#pragma unroll
  for (int u = 0; u < kStreamLoads; ++u) {
    const int v = v0 + 32 * u + lane;
    cur[u] = v < v1 ? __ldcg(row4 + v) : make_uint4(0u, 0u, 0u, 0u);
  }
#pragma unroll 1
  for (int vb = v0; vb < v1; vb += 32 * kStreamLoads) {
    uint4 nxt[kStreamLoads];
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u) {
      const int v = vb + 32 * (kStreamLoads + u) + lane;
      nxt[u] = v < v1 ? __ldcg(row4 + v) : make_uint4(0u, 0u, 0u, 0u);
    }
    // A batch inside the range and clear of the forced ranges holds radix members only.
    const bool bulk = !fp.select_forced && 4 * vb >= fp.nb &&
                      4 * (vb + 32 * kStreamLoads) <= fp.ne && vb + 32 * kStreamLoads <= v1;
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u) {
      const int i0 = 4 * (vb + 32 * u + lane);
      const uint32_t kmax = max(max(cur[u].x, cur[u].y), max(cur[u].z, cur[u].w));
      const bool reach = radix && kmax >= lo;
      const bool maybe = bulk ? reach : (i0 < iend && (reach || i0 < fp.nb || i0 + 3 >= fp.ne));
      if (!__any_sync(kFull, maybe))
        continue;
      stream_list_quad(cur[u], i0, iend, fp, radix, thr16, list, n, ns, nc, lane);
    }
#pragma unroll
    for (int u = 0; u < kStreamLoads; ++u)
      cur[u] = nxt[u];
  }
}

// Whether the 32 list entries [p0, p0 + 32) of a warp are selected (warp-collective); eqr counts
// the bucket keys equal to the final threshold before the chunk in id order and is advanced.
__device__ __forceinline__ bool stream_entry_selected(const uint2 *list, int n, int p0,
                                                      uint32_t thr, int shift, int equal_needed,
                                                      bool take_all_equal, int &eqr, uint32_t lt,
                                                      int lane, int &id) {
  const int p = p0 + lane;
  bool sel = false, eq = false;
  id = 0;
  if (p < n) {
    const uint2 en = list[p];
    id = int(en.x & ~kStreamSelBit);
    if (en.x & kStreamSelBit) {
      sel = true;
    } else {
      const uint32_t kp = en.y >> shift;
      sel = kp > thr;
      eq = kp == thr;
    }
  }
  const uint32_t eb = __ballot_sync(kFull, eq);
  if (eq)
    sel = take_all_equal || eqr + __popc(eb & lt) < equal_needed;
  eqr += __popc(eb);
  return sel;
}

// kBySum: list from the group maxima (sv holds their first batch), else from the whole row.
template <bool kBySum>
__device__ __forceinline__ bool
topk_stream_fast(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum, int count,
                 const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                 int *misc, int *ids, const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int tid,
                 int lane, int warp) {
  const bool radix = needed > 0;
  const int m0 = misc[0], m1 = misc[1], m2 = misc[2], m3 = misc[3];
  const uint32_t thr16 = uint32_t(m0);
  if (radix && m3 > kConsumerWarps * (kStreamCapW - kTopK))
    return false;
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  int n = 0, ns = 0, nc = 0;
  if constexpr (kBySum) {
    if (!stream_list_by_sum(row, sum, count, fp, radix, thr16, scratch, gs, sv, n, ns, nc, lane,
                            warp))
      return false;
  } else {
    stream_list_by_row(row, count, fp, radix, thr16, scratch, n, ns, nc, lane, warp);
  }
  if (lane == 0) {
    cnt[warp] = n;
    cnt[kConsumerWarps + warp] = ns;
    cnt[2 * kConsumerWarps + warp] = nc;
  }
  consumer_sync();
  int tot_s = 0, tot_c = 0;
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    over = over || cnt[w] > kStreamCapW;
    tot_s += cnt[kConsumerWarps + w];
    tot_c += cnt[2 * kConsumerWarps + w];
  }
  if (over || (radix ? (tot_c != m3 || tot_s + m2 != kTopK) : tot_s != kTopK)) {
    consumer_sync();
    return false;
  }
  const int n_w = cnt[warp];
  if (radix) {
#pragma unroll 1
    for (int shift = 8; shift >= 0; shift -= 8) {
      if (misc[2] >= misc[3])
        break;
      const uint32_t prefix = uint32_t(misc[0]);
      uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
      whist4[tid] = make_uint4(0u, 0u, 0u, 0u);
      whist4[tid + kConsumerThreads] = make_uint4(0u, 0u, 0u, 0u);
      consumer_sync();
      int *wh = whist + warp * 256;
#pragma unroll 1
      for (int p = lane; p < n_w; p += 32) {
        const uint2 en = list[p];
        if (!(en.x & kStreamSelBit) && (en.y >> (shift + 8)) == prefix)
          atomicAdd(wh + int((en.y >> shift) & 255u), 1);
      }
      consumer_sync();
      int total = 0;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w)
        total += whist[w * 256 + tid];
      hist[tid] = total;
      consumer_sync();
      topk_select_digit(hist, misc[2], shift, misc, lane, warp);
    }
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  // Bucket keys equal to the final threshold, per warp.
  int neq = 0;
#pragma unroll 1
  for (int p0 = 0; p0 < n_w; p0 += 32) {
    const int p = p0 + lane;
    bool eq = false;
    if (p < n_w) {
      const uint2 en = list[p];
      eq = !(en.x & kStreamSelBit) && (en.y >> shift) == thr;
    }
    neq += __popc(__ballot_sync(kFull, eq));
  }
  if (lane == 0)
    cnt[3 * kConsumerWarps + warp] = neq;
  consumer_sync();
  int eq0 = 0;
  for (int w = 0; w < warp; ++w)
    eq0 += cnt[3 * kConsumerWarps + w];
  // Selected entries per warp.
  int nsel = 0;
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      nsel += __popc(__ballot_sync(kFull, sel));
    }
  }
  if (lane == 0)
    cnt[4 * kConsumerWarps + warp] = nsel;
  consumer_sync();
  int slot0 = 0, total_sel = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const int c = cnt[4 * kConsumerWarps + w];
    slot0 += w < warp ? c : 0;
    total_sel += c;
  }
  if (total_sel != kTopK) {
    // Not reachable with consistent histograms: restore the 16-bit selection for the row passes.
    consumer_sync();
    if (tid == 0) {
      misc[0] = m0;
      misc[1] = m1;
      misc[2] = m2;
      misc[3] = m3;
    }
    consumer_sync();
    return false;
  }
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      const uint32_t sb = __ballot_sync(kFull, sel);
      if (sel)
        ids[slot0 + __popc(sb & lt)] = id;
      slot0 += __popc(sb);
    }
  }
  consumer_sync();
  return true;
}

// Long-history TopK without SCORE histograms (a streaming row has no histogram row).
// A pure group lies inside the radix range [nb, ne): its stored maximum is a radix key. The
// `needed` largest pure maxima are distinct radix keys, so the needed-th largest radix key is at
// least the needed-th largest pure maximum; with lo16 a 16-bit prefix at or below that maximum,
// every key the selection can take lies in a group whose maximum reaches lo16 << 16 or that
// touches the forced ranges. Those groups are listed (forced ids marked selected, radix keys with
// a prefix >= lo16 kept with their keys), the threshold's 16-bit prefix is selected among the
// listed keys by their distance below the largest one, and the bucket is refined and placed as in
// topk_stream_fast: ids and order equal those of the full-row passes, which remain the fallback.

// Lists the forced ids (bit 31) and the radix members with a 16-bit prefix >= lo16 of ids
// i0 .. i0 + 3 (ids >= iend skipped) behind the warp's earlier entries, lanes in id order.
__device__ __forceinline__ void stream_cand_quad(const uint4 &kv, int i0, int iend,
                                                 const ForcePlan &fp, uint32_t lo16, uint2 *list,
                                                 int &n, int &ns, int &nc, uint32_t &kmax,
                                                 int lane) {
  const uint32_t key[4] = {kv.x, kv.y, kv.z, kv.w};
  uint32_t ms = 0u, mc = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    if (i < iend) {
      if (radix_member(i, fp)) {
        if ((key[j] >> 16) >= lo16) {
          mc |= 1u << j;
          kmax = max(kmax, key[j]);
        }
      } else if (!fp.select_forced) {
        ms |= 1u << j;
      }
    }
  }
  const uint32_t fm = ms | mc;
  const int c = __popc(fm);
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  int pos = n + incl - c;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((fm >> j) & 1u) {
      if (pos < kStreamCapW)
        list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
      ++pos;
    }
  }
  n += __shfl_sync(kFull, incl, 31);
  ns += int(__reduce_add_sync(kFull, uint32_t(__popc(ms))));
  nc += int(__reduce_add_sync(kFull, uint32_t(__popc(mc))));
}

// Listing from the group maxima (sv holds the warp's first batch): false (CTA-uniform) when a
// warp's group list overflows.
__device__ __forceinline__ bool
stream_list_cand_by_sum(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum,
                        int count, const ForcePlan &fp, uint32_t lo16, uint8_t *scratch,
                        const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int &n, int &ns, int &nc,
                        uint32_t &kmax, int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *glist = reinterpret_cast<int *>(scratch + kStreamGroupOff) + warp * kGroupCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lo = lo16 << 16;
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  int nh = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
    uint4 nxt[kSumLoads];
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * (kSumLoads + u) + lane;
      nxt[u] = q < gs.q1 ? __ldcg(sum4 + q) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint32_t m[4] = {sv[u].x, sv[u].y, sv[u].z, sv[u].w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit =
            q < gs.q1 && g < gs.ng && (m[j] >= lo || e < fp.nb || e + kIdxSumBlocks - 1 >= fp.ne);
        hm |= (hit ? 1u : 0u) << j;
      }
      if (!__any_sync(kFull, hm != 0u))
        continue;
      const int c = __popc(hm);
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(kFull, incl, o);
        if (lane >= o)
          incl += t;
      }
      int pos = nh + incl - c;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((hm >> j) & 1u) {
          if (pos < kGroupCapW)
            glist[pos] = g0 + j;
          ++pos;
        }
      }
      nh += __shfl_sync(kFull, incl, 31);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = nxt[u];
  }
  if (lane == 0)
    cnt[5 * kConsumerWarps + warp] = nh;
  consumer_sync();
  bool over = false;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    over = over || cnt[5 * kConsumerWarps + w] > kGroupCapW;
  if (over)
    return false;
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  constexpr int kQuads = kIdxSumBlocks / 4;
  constexpr int kGroupsPerPass = 32 / kQuads;
#pragma unroll 1
  for (int it = 0; it < nh; it += kGroupsPerPass * kGroupLoads) {
    uint4 kv[kGroupLoads];
    int ia[kGroupLoads];
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u) {
      const int gi = it + kGroupsPerPass * u + lane / kQuads;
      kv[u] = make_uint4(0u, 0u, 0u, 0u);
      ia[u] = count;
      if (gi < nh) {
        const int i0 = glist[gi] * kIdxSumBlocks + 4 * (lane % kQuads);
        if (i0 < count) {
          ia[u] = i0;
          kv[u] = __ldcg(row4 + (i0 >> 2));
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kGroupLoads; ++u)
      stream_cand_quad(kv[u], ia[u], count, fp, lo16, list, n, ns, nc, kmax, lane);
  }
  return true;
}

// Sum of the eight warp histograms into hist, then (warp 0) the digit of the rank-th largest
// key: misc[4] = digit, misc[5] = rank inside it, misc[6] = its population (CTA-wide).
__device__ __forceinline__ void stream_hist_select(int *hist, const int *whist, int rank, int *misc,
                                                   int tid, int lane, int warp) {
  int total = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    total += whist[w * 256 + tid];
  hist[tid] = total;
  consumer_sync();
  if (warp == 0) {
    int d, r;
    digit_select_warp(hist, rank, d, r, lane);
    if (lane == 0) {
      misc[4] = d;
      misc[5] = r;
      misc[6] = hist[d];
    }
  }
  consumer_sync();
}

// needed > 0, !fp.select_forced. False (CTA-uniform, behind a CTA barrier) sends the token to
// the full-row passes.
__device__ __forceinline__ bool
topk_stream_groupmax(const uint32_t *__restrict__ row, const uint32_t *__restrict__ sum, int count,
                     const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                     int *misc, int *ids, const StreamSumSeg &gs, uint4 (&sv)[kSumLoads], int tid,
                     int lane, int warp) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  int *wh = whist + warp * 256;

  // The largest pure-group maximum and the number of pure groups.
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  uint32_t gmax = 0u;
  int npure = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? sv[u] : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        if (q < gs.q1 && e >= fp.nb && e + kIdxSumBlocks <= fp.ne) {
          gmax = max(gmax, m[j]);
          ++npure;
        }
      }
    }
  }
  gmax = __reduce_max_sync(kFull, gmax);
  npure = int(__reduce_add_sync(kFull, uint32_t(npure)));
  if (lane == 0) {
    cnt[6 * kConsumerWarps + warp] = int(gmax);
    cnt[7 * kConsumerWarps + warp] = npure;
  }
  consumer_sync();
  uint32_t top = 0u;
  int tot_pure = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    top = max(top, uint32_t(cnt[6 * kConsumerWarps + w]));
    tot_pure += cnt[7 * kConsumerWarps + w];
  }
  if (tot_pure < needed || top == 0u)
    return false;
  // The pure maxima by 16-bit prefix distance below the largest (bin 255 - d; d >= 255 in bin 0).
  const uint32_t top16 = top >> 16;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? sv[u] : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        if (q < gs.q1 && e >= fp.nb && e + kIdxSumBlocks <= fp.ne) {
          const uint32_t d = top16 - (m[j] >> 16);
          atomicAdd(wh + int(d >= 255u ? 0u : 255u - d), 1);
        }
      }
    }
  }
  consumer_sync();
  stream_hist_select(hist, whist, needed, misc, tid, lane, warp);
  const int da = misc[4];
  if (da <= 0)
    return false;
  const uint32_t lo16 = top16 - uint32_t(255 - da);

  int n = 0, ns = 0, nc = 0;
  uint32_t kmax = 0u;
  if (!stream_list_cand_by_sum(row, sum, count, fp, lo16, scratch, gs, sv, n, ns, nc, kmax, lane,
                               warp))
    return false;
  kmax = __reduce_max_sync(kFull, kmax);
  if (lane == 0) {
    cnt[warp] = n;
    cnt[kConsumerWarps + warp] = ns;
    cnt[2 * kConsumerWarps + warp] = nc;
    cnt[6 * kConsumerWarps + warp] = int(kmax);
  }
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  consumer_sync();
  int tot_s = 0, tot_c = 0;
  bool over = false;
  uint32_t ktop = 0u;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    over = over || cnt[w] > kStreamCapW;
    tot_s += cnt[kConsumerWarps + w];
    tot_c += cnt[2 * kConsumerWarps + w];
    ktop = max(ktop, uint32_t(cnt[6 * kConsumerWarps + w]));
  }
  if (over || tot_s != fp.forced || tot_c < needed)
    return false;
  const int n_w = cnt[warp];
  // The threshold's 16-bit prefix among the listed keys (all >= lo16 << 16, the largest ktop).
  const uint32_t ktop16 = ktop >> 16;
#pragma unroll 1
  for (int p = lane; p < n_w; p += 32) {
    const uint2 en = list[p];
    if (!(en.x & kStreamSelBit)) {
      const uint32_t d = ktop16 - (en.y >> 16);
      atomicAdd(wh + int(d >= 255u ? 0u : 255u - d), 1);
    }
  }
  consumer_sync();
  stream_hist_select(hist, whist, needed, misc, tid, lane, warp);
  if (misc[4] <= 0)
    return false;
  if (tid == 0) {
    misc[0] = int(ktop16 - uint32_t(255 - misc[4]));
    misc[1] = 16;
    misc[2] = misc[5];
    misc[3] = misc[6];
  }
  consumer_sync();
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    const uint32_t prefix = uint32_t(misc[0]);
    whist4[tid] = zero;
    whist4[tid + kConsumerThreads] = zero;
    consumer_sync();
#pragma unroll 1
    for (int p = lane; p < n_w; p += 32) {
      const uint2 en = list[p];
      if (!(en.x & kStreamSelBit) && (en.y >> (shift + 8)) == prefix)
        atomicAdd(wh + int((en.y >> shift) & 255u), 1);
    }
    consumer_sync();
    int total = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total += whist[w * 256 + tid];
    hist[tid] = total;
    consumer_sync();
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = max(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  int neq = 0;
#pragma unroll 1
  for (int p0 = 0; p0 < n_w; p0 += 32) {
    const int p = p0 + lane;
    bool eq = false;
    if (p < n_w) {
      const uint2 en = list[p];
      eq = !(en.x & kStreamSelBit) && (en.y >> shift) == thr;
    }
    neq += __popc(__ballot_sync(kFull, eq));
  }
  if (lane == 0)
    cnt[3 * kConsumerWarps + warp] = neq;
  consumer_sync();
  int eq0 = 0;
  for (int w = 0; w < warp; ++w)
    eq0 += cnt[3 * kConsumerWarps + w];
  int nsel = 0;
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      nsel += __popc(__ballot_sync(kFull, sel));
    }
  }
  if (lane == 0)
    cnt[4 * kConsumerWarps + warp] = nsel;
  consumer_sync();
  int slot0 = 0, total_sel = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const int c = cnt[4 * kConsumerWarps + w];
    slot0 += w < warp ? c : 0;
    total_sel += c;
  }
  if (total_sel != kTopK) {
    consumer_sync();
    return false;
  }
  {
    int eqr = eq0;
#pragma unroll 1
    for (int p0 = 0; p0 < n_w; p0 += 32) {
      int id;
      const bool sel = stream_entry_selected(list, n_w, p0, thr, shift, equal_needed,
                                             take_all_equal, eqr, lt, lane, id);
      const uint32_t sb = __ballot_sync(kFull, sel);
      if (sel)
        ids[slot0 + __popc(sb & lt)] = id;
      slot0 += __popc(sb);
    }
  }
  consumer_sync();
  return true;
}

// ---- row selects (the single-request stack's, with the row addresses as arguments) ------------
// A unit's SCORE input is ready when the unit is claimed at the queue head (topk_unit_ready: its
// request's SCORE ticket at its final count or stamp_s, or a record request's SCORE units all
// claimed; no ready-queue entry is written; a record call's rank-select units then read their key
// records); the CTA's mbarriers are reused across units at the caller's parity.

// the coarse digit select runs on warp kCoarseWarp (not warp 0, whose lane 0 is thread 0: the
// select's histogram loads and its instructions' fetch would wait for thread 0's staging), so the
// select and the staging issue run side by side; warp kCoarseWarp's lane 0 is the only writer of
// misc[0 .. 3] and misc[5] when needed > 0 (topk_stage_compact writes them only when needed <= 0,
// when no select runs); every reader follows the consumer barrier below
constexpr int kCoarseWarp = 2;
static_assert(kCoarseWarp != 0 && kCoarseWarp < kConsumerWarps,
              "the coarse select's warp is not thread 0's (the staging)");
// the key row's mbarrier (indexer_batch_body.cuh s_topk_bar[1])
constexpr uint32_t kKeyBar = 8u;
// the fine digit of an aliased coarse digit (topk_pass12_compact's rare branch: the coarse digit's
// fine bins also count keys of another coarse digit with the same low three bits) out of line: the
// key row's wait, the 16-bit histogram over the row and its digit select, the same code and values
// as inline; so the common path (the fine digit from the staged fine row) stays contiguous in the
// cold compact unit (as topk_select_slow)
__device__ __noinline__ void topk_fine_digit_alias(const uint32_t *__restrict__ row, int count,
                                                   const ForcePlan fp, int *hist, int *whist,
                                                   int *misc, uint32_t bar, uint32_t parity,
                                                   int tid, int lane, int warp) {
  mbar_wait(bar + kKeyBar, parity); // the key row landed (every consumer thread)
  topk_digit_hist(row, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
  topk_select_digit(hist, misc[2], 16, misc, lane, warp);
}
__device__ __forceinline__ void
topk_pass12_compact(const uint32_t *__restrict__ ghist, const uint32_t *row, int count,
                    const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                    int *misc, uint32_t bar, uint32_t parity, int tid, int lane, int warp) {
  if (warp == kCoarseWarp && needed > 0) {
    int d1, r1, pop1, alias;
    digit_select_warp_coal_alias(ghist, needed, d1, r1, pop1, alias, lane);
    if (lane == 0) {
      misc[0] = d1;
      misc[1] = 24;
      misc[2] = r1;
      misc[3] = pop1;
      misc[5] = alias != 0 ? 1 : 0;
    }
  }
  if (tid == 0)
    mbar_wait(bar, parity);
  consumer_sync();
  if (needed > 0) {
    if (misc[5] == 0) {
      // the staged row's bins interleaved (fine_word); group misc[0] & 7 read through it
      const int *frow = reinterpret_cast<const int *>(scratch + kFineStageOff);
      topk_select_digit_fine(frow, misc[0] & 7, misc[2], misc, lane, warp);
    } else {
      topk_fine_digit_alias(row, count, fp, hist, whist, misc, bar, parity, tid, lane, warp);
    }
  }
}

// All 256 consumer threads, after topk_pass12_compact selected the 16-bit threshold bucket
// (misc[0] = its prefix, misc[1] = 16) with r = misc[2] of its pop = misc[3] members still needed
// (r < pop): the bucket resolved from a list of its members instead of the 8-bit refinement
// passes over the row (topk_refine). One pass classifies the thread's ids as the classification
// below does at shift 16 (sure: a forced id of an unforced selection, or a radix member above the
// bucket; member: a radix member in the bucket) and lists the members (key, id); each member's
// position in the order (key descending, id ascending) is counted over the list, the first r are
// taken; the ids then land in ascending order at scratch + kIdsOff. The selected set is the one
// of topk_refine + the classification: the members above the refined threshold and the first ids
// (ascending) of its ties, i.e. the first r members in that order (a refinement that stops at a
// whole sub-bucket takes every member at or above it, again the first r). False (CTA-uniform,
// before any id is written): more members than kCandCap or a list that disagrees with the
// histogram count; the caller then runs the refinement passes (misc[0..3] untouched).
constexpr int kCandCap = kConsumerThreads; // one member per thread in the ordering pass
constexpr int kCandCountWord = 29;         // misc word: listed members (zeroed at the staging)
constexpr int kCandOwnerMax = 64;          // lists ranked by their owners (no flag pass)
static_assert(kCandCountWord >= 8 + kConsumerWarps + 1 && kCandCountWord != 26 &&
                  kCandCountWord != 27 && kCandCountWord < 32,
              "a free select word (misc[8 .. 16] hold the block-scan sums, 26 / 27 the quarter's)");
static_assert(kCandCap * 8 <= kConsumerWarps * 256 * 4 && kCandCap <= 256,
              "the member list in the warp-histogram words, its flags in the histogram words");
// A listed member's composite: (key & 0xffff) << 16 | (0xffff - id). Every member's key has the
// bucket's 16-bit prefix (key >> 16 == the bucket), and ids are below kMaxBlocks <= 2^16, so the
// composites are distinct and order the members exactly as (key descending, id ascending): a larger
// composite is an earlier member.
static_assert(kMaxBlocks <= 65536, "member ids fit the composite's low 16 bits");
__device__ __forceinline__ uint32_t cand_composite(uint32_t key, int id) {
  return ((key & 0xffffu) << 16) | (0xffffu - uint32_t(id));
}
// the flag pass of a member list longer than kCandOwnerMax (thread p ranks entry p, one consumer
// barrier, the owners read their flags) out of line: a CTA-uniform call, taken only when the 16-bit
// threshold bucket holds more than kCandOwnerMax members, so the common path of topk_select_cands
// (the owners' ranking, then the ids) is contiguous for the cold instruction fetch of a call's tail
// units. The same loads, compares, barrier and take mask (returned: the sure ids' mask
// plus the taken members)
__device__ __noinline__ uint64_t topk_cands_flag_pass(const uint32_t *list, int *flag, int n, int r,
                                                      int tid, int pos0, uint64_t cand_mask,
                                                      uint64_t take) {
  const uint4 *list4 = reinterpret_cast<const uint4 *>(list);
  const int n4 = n >> 2;
  if (tid < n) {
    const uint32_t me = list[tid];
    int before = 0;
#pragma unroll 2
    for (int q = 0; q < n4; ++q) {
      const uint4 o = list4[q];
      before += int(o.x > me) + int(o.y > me) + int(o.z > me) + int(o.w > me);
    }
#pragma unroll 1
    for (int q = n4 << 2; q < n; ++q)
      before += int(list[q] > me);
    flag[tid] = before < r ? 1 : 0;
  }
  consumer_sync();
  int p = pos0;
#pragma unroll 1
  for (uint64_t m = cand_mask; m; m &= m - 1u) {
    const int j = __ffsll((long long)m) - 1;
    if (flag[p] != 0)
      take |= uint64_t(1) << j;
    ++p;
  }
  return take;
}
__device__ __forceinline__ bool topk_select_cands(const uint32_t *row, int count,
                                                  const ForcePlan &fp, int *hist, int *whist,
                                                  int *ids, int *misc, uint32_t *wsum, int tid,
                                                  int lane, int warp) {
  uint32_t *list = reinterpret_cast<uint32_t *>(whist); // [kCandCap] member composites
  int *flag = hist;                                     // [kCandCap] 1: taken
  const uint32_t thr16 = uint32_t(misc[0]);
  const int r = misc[2], pop = misc[3];
  // a contiguous range of a multiple of four ids per thread (<= 64: kMaxBlocks), so the keys come
  // in 16-B shared loads (lane t's range starts at 16-B unit (items / 4) t: an odd unit stride,
  // conflict-free); ids stay ascending in thread order
  const int items = ((count + 4 * kConsumerThreads - 1) / (4 * kConsumerThreads)) * 4;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  static_assert(kMaxBlocks <= 64 * kConsumerThreads, "at most 64 ids per thread (64-bit masks)");
  // the classification at shift 16, per id i = i0 + j of the thread's range (bit j): forced ids
  // (i < nb or i >= ne: the two contiguous windows, one mask computed once per thread) and the key
  // compares of every id (above the bucket: key > hi; in it: lo <= key <= hi), combined as
  //   unforced selection: sure = forced | above, member = ~forced & in (radix members = ~forced);
  //   forced selection:   sure = forced & above, member = forced & in (radix members = forced);
  // the bits of the per-id predicates sure = !select_forced && forced, then for a radix member
  // sure = (key >> 16) > bucket, member = (key >> 16) == bucket
  uint64_t sure_mask = 0u, cand_mask = 0u;
  {
    const auto low_bits = [](int n) -> uint64_t {
      return n <= 0 ? 0ull : n >= 64 ? ~0ull : (uint64_t(1) << n) - 1ull;
    };
    const uint64_t forced = (low_bits(fp.nb - i0) | ~low_bits(fp.ne - i0)) &
                            low_bits(nitem); // ids < nb, ids >= ne, of the range only
    const uint32_t lo = thr16 << 16, hi = lo | 0xffffu;
    // above: key > hi; in: lo <= key <= hi (key - lo <= 0xffff); ids >= nitem masked below
    uint64_t above = 0u, in = 0u;
    const uint4 *row4 = reinterpret_cast<const uint4 *>(row + i0);
    // rolled: the select runs once per TOPK unit on an SM whose instruction cache does not hold it
    // (the code's fetch, not its execution, dominates its time, so the shorter rolled loop takes
    // less of it)
#pragma unroll 1
    for (int q = 0; q < (nitem + 3) / 4; ++q) {
      const uint4 v = row4[q];
      const uint32_t k[4] = {v.x, v.y, v.z, v.w};
      uint32_t ab = 0u, ib = 0u;
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        ab |= uint32_t(k[z] > hi) << z;
        ib |= uint32_t(k[z] - lo <= 0xffffu) << z;
      }
      above |= uint64_t(ab) << (4 * q);
      in |= uint64_t(ib) << (4 * q);
    }
    above &= low_bits(nitem);
    in &= low_bits(nitem);
    if (fp.select_forced) {
      sure_mask = forced & above;
      cand_mask = forced & in;
    } else {
      sure_mask = forced | above;
      cand_mask = ~forced & in;
    }
  }
  // the members into the list: positions from one shared-memory atomic per thread that holds
  // members; the list's order is free (a member's rank counts the composites above its own over the
  // whole list), so the ranks and the take mask do not depend on it
  const int nc = __popcll(cand_mask);
  const int pos0 = nc > 0 ? atomicAdd(misc + kCandCountWord, nc) : 0;
  {
    int p = pos0;
#pragma unroll 1
    for (uint64_t m = cand_mask; m; m &= m - 1u) {
      const int j = __ffsll((long long)m) - 1;
      if (p < kCandCap)
        list[p] = cand_composite(row[i0 + j], i0 + j);
      ++p;
    }
  }
  consumer_sync();
  const int n = misc[kCandCountWord];
  if (n > kCandCap || n != pop)
    return false;
  // each member's position in the order (key descending, id ascending): the members whose composite
  // exceeds its own (four per 16-B shared load); the first r are taken. A list of at most
  // kCandOwnerMax members is ranked by the threads that listed them, each for its own members (the
  // composite it stored at list[p]), so the take mask needs no flag words and no consumer barrier;
  // a longer list takes the flag pass (thread p ranks entry p, one consumer barrier, the owners
  // read their flags: out of line, topk_cands_flag_pass), which spreads its n^2 compares over n
  // threads. The same ranks and the same take mask either way.
  const uint4 *list4 = reinterpret_cast<const uint4 *>(list);
  const int n4 = n >> 2;
  uint64_t take = sure_mask;
  if (n <= kCandOwnerMax) { // CTA-uniform
    int p = pos0;
#pragma unroll 1
    for (uint64_t m = cand_mask; m; m &= m - 1u) {
      const int j = __ffsll((long long)m) - 1;
      const uint32_t me = list[p];
      int before = 0;
#pragma unroll 2
      for (int q = 0; q < n4; ++q) {
        const uint4 o = list4[q];
        before += int(o.x > me) + int(o.y > me) + int(o.z > me) + int(o.w > me);
      }
#pragma unroll 1
      for (int q = n4 << 2; q < n; ++q)
        before += int(list[q] > me);
      if (before < r)
        take |= uint64_t(1) << j;
      ++p;
    }
  } else {
    take = topk_cands_flag_pass(list, flag, n, r, tid, pos0, cand_mask, take);
  }
  // the ids in ascending order from the thread's exclusive prefix of the taken counts: its warp's
  // lanes below it (an in-warp scan) plus the totals of the warps below it, read behind one
  // consumer barrier
  const uint32_t cnt = uint32_t(__popcll(take));
  uint32_t tincl = cnt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t q = __shfl_up_sync(kFull, tincl, o);
    if (lane >= o)
      tincl += q;
  }
  if (lane == 31)
    wsum[warp] = tincl;
  consumer_sync();
  // the eight warp totals in two 16-B shared loads (wsum: misc word 8, 16-B aligned, static_assert
  // at kMiscOff); the same sum
  const uint4 tw0 = *reinterpret_cast<const uint4 *>(wsum),
              tw1 = *reinterpret_cast<const uint4 *>(wsum + 4);
  const uint32_t twv[kConsumerWarps] = {tw0.x, tw0.y, tw0.z, tw0.w, tw1.x, tw1.y, tw1.z, tw1.w};
  uint32_t below = 0u;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    below += w < warp ? twv[w] : 0u;
  int slot = int(below + tincl - cnt);
#pragma unroll 1
  for (uint64_t m = take; m; m &= m - 1u) {
    const int j = __ffsll((long long)m) - 1;
    if (slot < kTopK)
      ids[slot] = i0 + j;
    ++slot;
  }
  consumer_sync();
  return true;
}

// One thread (tid 0): the select words, then the compact fine row and the keys into shared memory.
__device__ __forceinline__ void topk_stage_compact(const uint32_t *keys_t, const uint32_t *fine_t,
                                                   int count, int needed, uint8_t *scratch,
                                                   int *misc, uint32_t bar) {
  if (needed <= 0) { // else the coarse select's lane writes them (topk_pass12_compact)
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
    misc[5] = 0;
  }
  misc[26] = 0;
  misc[27] = 0;
  misc[kCandCountWord] = 0; // topk_select_cands: members of the threshold bucket listed
  // the row's writers (SCORE's key stores and fine counts) fenced before their unit's release
  // (indexer_batch_score.cuh store_and_count / store_and_count2); this issuing thread's fence after
  // its acquire (topk_request_wait) is kept in addition
  fence_proxy_async_global();
  // the issuing thread's proxy fence for the shared bytes as well: the fine stage (kFineStageOff
  // ..) overwrites SCORE's block-table rows (kBtOff ..), which the server lane read with generic
  // loads before its last claim-ahead response (the release this thread acquired before its claims
  // ran out; the server lane also fences, fence.proxy.async.shared::cta before each response's
  // release, score_ahead_serve); the rows are written by the server lane's bulk copies at its
  // start, whose mbarrier phase this thread waited for before the unit (indexer_batch_body.cuh
  // index_tail)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
  // the fine row on bar (the fine digit's wait), then the keys on bar + kKeyBar (each consumer
  // waits before its first key read); both complete once per compact unit
  mbar_arrive_expect_tx(bar, kFineCompactTokBytes);
  bulk_g2s(smem_u32(scratch + kFineStageOff), fine_t, kFineCompactTokBytes, bar);
  mbar_arrive_expect_tx(bar + kKeyBar, bytes);
  bulk_g2s(smem_u32(scratch + kKeysOff), keys_t, bytes, bar + kKeyBar);
}

// topk_select's path when topk_select_cands declined (or needed <= 0): the refinement passes, then
// the classification of every id against the refined threshold and the ids in ascending order at
// ids; out of line.
__device__ __noinline__ void topk_select_slow(const uint32_t *__restrict__ row, int count,
                                              const ForcePlan fp, int needed, int *hist, int *whist,
                                              int *ids, int *misc, uint32_t *wsum, int tid,
                                              int lane, int warp) {
  if (needed > 0)
    topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  // the classification of topk_select_cands' form: a contiguous range of a multiple of four ids per
  // thread (<= 64: kMaxBlocks; ids stay ascending in thread order, so the slots below are the
  // same), the keys in 16-B shared loads (a long row's range of 36 ids is an odd 16-B unit stride,
  // conflict-free), the forced and radix-member bits as masks computed once per thread, the two
  // compares of four keys per load; per id the same predicates as a per-id test:
  //   radix member (forced == select_forced) of a selection with needed > 0:
  //     sure = (key >> shift) > thr, eq = (key >> shift) == thr;
  //   otherwise: sure = !select_forced && forced, eq = false
  const int items = ((count + 4 * kConsumerThreads - 1) / (4 * kConsumerThreads)) * 4;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  static_assert(kMaxBlocks <= 64 * kConsumerThreads, "at most 64 ids per thread (64-bit masks)");
  uint64_t sure_mask = 0u, eq_mask = 0u;
  {
    const auto low_bits = [](int n) -> uint64_t {
      return n <= 0 ? 0ull : n >= 64 ? ~0ull : (uint64_t(1) << n) - 1ull;
    };
    const uint64_t valid = low_bits(nitem);
    const uint64_t forced = (low_bits(fp.nb - i0) | ~low_bits(fp.ne - i0)) & valid;
    const uint64_t member = fp.select_forced ? forced : (~forced & valid);
    if (needed > 0) {
      uint64_t above = 0u, equal = 0u;
      const uint4 *row4 = reinterpret_cast<const uint4 *>(row + i0);
#pragma unroll 3
      for (int q = 0; q < (nitem + 3) / 4; ++q) {
        const uint4 v = row4[q];
        const uint32_t k[4] = {v.x, v.y, v.z, v.w};
        uint32_t ab = 0u, eb4 = 0u;
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const uint32_t kp = k[z] >> shift;
          ab |= uint32_t(kp > thr) << z;
          eb4 |= uint32_t(kp == thr) << z;
        }
        above |= uint64_t(ab) << (4 * q);
        equal |= uint64_t(eb4) << (4 * q);
      }
      sure_mask = member & above;
      eq_mask = member & equal;
    }
    if (!fp.select_forced)
      sure_mask |= forced & ~member; // = forced (a forced id of an unforced selection)
  }
  const uint32_t packed = (uint32_t(__popcll(sure_mask)) << 16) | uint32_t(__popcll(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint64_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffsll((long long)m) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : imin(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = i0 + j;
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  consumer_sync();
}

// All 256 consumer threads: the compact select of one row; the ids land at scratch + kIdsOff.
__device__ __forceinline__ void
topk_select(const uint32_t *__restrict__ keys_t, const uint32_t *__restrict__ ghist,
            const uint32_t *__restrict__ fine_t, int count, int fb, int fe, uint8_t *scratch,
            uint32_t bar, uint32_t parity, int tid, int lane, int warp,
            uint32_t *head_seen = nullptr, const uint32_t *head = nullptr,
            uint32_t *claims_done = nullptr, uint32_t units = 0u) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  // the coarse digit select runs on warp kCoarseWarp beside thread 0's staging
  if (tid == 0)
    topk_stage_compact(keys_t, fine_t, count, needed, scratch, misc, bar);
  // thread 0's queue-head read (head: the call's TOPK queue head) issued here, right behind its
  // staging's proxy fences: no fence of thread 0 follows in the select, so the load's round trip
  // runs under the select and topk_unit_run's claims_done test after it does not hold thread 0, and
  // with it the publication's first consumer barrier, for the load; a lower bound of the head (it
  // only grows)
  if (tid == 0 && head != nullptr)
    *head_seen = ld_relaxed_gpu(head);
  // thread 0's select words (misc[26], misc[27], kCandCountWord; misc[0 .. 5] only when
  // needed <= 0) precede every reader through the consumer barrier in topk_pass12_compact
  __syncwarp();
  topk_pass12_compact(ghist, row, count, fp, needed, scratch, hist, whist, misc, bar, parity, tid,
                      lane, warp);
  // the release of claims_done (thread 0: the head read above, its last claim-set access, saw every
  // unit of the call claimed; the CTA's SCORE claims are over and it holds no ticket:
  // claims_done != nullptr) made here, behind the two digit selects: the head's value returned
  // under the digits' copies and selects (its register is read here), the release's MEMBAR.ALL.CTA
  // has no global store of thread 0 to wait for (its accesses since the staging: the head load,
  // shared memory and the mbarrier), and the server lane's exit count (exit_count_early's
  // atom.add.acq_rel.gpu) then runs under the bucket select and the publication instead of behind
  // the publication on the CTA barrier ahead of the exit. Thread 0 makes no claim-set access after
  // it (the compact path reads no head after the select; the loop ends behind the publication's
  // barriers, which every consumer passes after this store)
  if (tid == 0 && claims_done != nullptr && head != nullptr && *head_seen >= units)
    asm volatile("st.release.cta.shared::cta.u32 [%0], 1;" ::"r"(smem_u32(claims_done)) : "memory");
  // each consumer waits for the key row itself before the list / refinement reads it
  mbar_wait(bar + kKeyBar, parity);
  // a bucket of a few members: resolved from their list (the same ids), else the refinement; also a
  // bucket taken whole (r = pop: every member has fewer than pop members ahead of it, so the list
  // takes them all, the ids of topk_refine's take-all classification), so the units of a call share
  // one resolution path (its code is in the L2 behind the call's first units; the take-all path's
  // refinement and full classification would run from HBM on a call's tail units)
  if (needed > 0 && misc[2] <= misc[3] && misc[3] <= kCandCap &&
      topk_select_cands(row, count, fp, hist, whist, ids, misc, wsum, tid, lane, warp))
    return;
  // the refinement passes and the generic classification out of line (a call taken only when the
  // bucket list declines: more than kCandCap members, a list that disagrees with the histogram
  // count, or needed <= 0), so the compact select's common path is contiguous and short (a cold
  // unit's time is mostly its instruction fetch); the same code and values
  topk_select_slow(row, count, fp, needed, hist, whist, ids, misc, wsum, tid, lane, warp);
}

// All 256 consumer threads: the compact select of a row of at most kConsumerThreads blocks by
// ranks: thread i holds block i; a radix member's composite (key << 32 | ~i) orders by the
// descending key with ties to the smaller id, a non-member's composite is 0; a member is selected
// when fewer than fp.rank composites exceed its own, a non-member when it is a forced id of an
// unforced selection: the selection of topk_select, ids ascending at scratch + kIdsOff. The keys
// are read through L2 behind the claim's acquire of the unit (then the consumer barrier); the
// CTA's mbarrier is not used.
struct TopkArgs;
__device__ __forceinline__ uint32_t topk_ack_peek(const TopkArgs &a, int tid);
__device__ __forceinline__ uint32_t topk_ack_acquire_early(const TopkArgs &a, int tid,
                                                           uint32_t ack_peek, bool dry);
// The key records of a rank-select row (indexer_batch_score.cuh readout: record j = blocks 2 j and
// 2 j + 1, 16 B {key 2 j, key 2 j + 1, epoch, kRecCheck} at byte 16 j of the token's fine histogram
// words, stored by the SCORE unit of those blocks with one 16-B store; word 3 a NaN check word).
// Thread i holds block i: lane 2 m of a visible pair (2 j < count) polls record i / 2 (relaxed 16-B
// loads, ld_rec_gpu) until words 2 / 3 are {the call's epoch, kRecCheck} (one 64-bit test), on its
// own (each next load as soon as the previous one returned); then lane 2 m hands the pair to lane 2
// m + 1 (warp shuffle; no consumer barrier, the keys' cross-thread reads follow topk_select_rank's
// barrier); lane 2 m clears the record after the unit's publication (topk_unit_run: the row's words
// are zero again outside the call; its only writer stored it before the valid load, and it is read
// by no one else). Self-validating records: no acquire is needed for the keys; the unit reads no
// other datum of SCORE (the record requests rely on this: a record request's unit may be claimed
// before the SCORE units that store its records have run; the polls wait for them). A dry unit
// reads the weight pages as records without the tag test and clears nothing.
__device__ __forceinline__ uint32_t rank_rec_key(const uint8_t *rec, int count, int i, int lane,
                                                 uint32_t tag, bool dry, const TopkArgs &a,
                                                 uint32_t &ack_peek) {
  const uint64_t tag64 = (uint64_t(kRecCheck) << 32) | tag; // words 2 / 3 of a valid record
  const bool even = (lane & 1) == 0;
  const bool needed = (i & ~1) < count;
  uint32_t k0 = 0u, k1 = 0u;
  // lane 2 m polls its record until it is valid on its own (each lane's next load as soon as its
  // previous one returned); no barrier after the polls (see below)
  uint64_t lo = 0u, hi = 0u;
  if (even && needed)
    ld_rec_gpu(rec + size_t(i >> 1) * 16u, lo, hi);
  // the ACK words' peeks (threads 32..38) behind the first record loads (relaxed loads: an acquire
  // load issued first would hold the record polls)
  ack_peek = dry ? 0u : topk_ack_peek(a, i);
  // a peek that allows the publication is acquired now, under the record polls
  // (topk_ack_acquire_early: the fence right after the peek); else at the publication
  // (topk_ack_acquire's acquire polls)
  ack_peek = topk_ack_acquire_early(a, i, ack_peek, dry);
  if (even && needed) {
#pragma unroll 1
    while (!dry && hi != tag64)
      ld_rec_gpu(rec + size_t(i >> 1) * 16u, lo, hi);
    k0 = uint32_t(lo);
    k1 = uint32_t(lo >> 32);
  }
  // no consumer barrier here: each record is cleared below by the lane that read it valid (the
  // records' only writer stored them before that valid load; their only reader is this unit), the
  // pair's keys reach the odd lane by a warp shuffle (the warp reconverges at __shfl_sync behind
  // its lanes' polls), and every cross-thread read of the keys follows topk_select_rank's consumer
  // barrier after the composites' stores. One shuffle: an even lane keeps its own key k0 (the
  // pair's first block), an odd lane takes the pair's second key k1 from the even lane; the same
  // key on every lane
  const uint32_t p1 = __shfl_sync(kFull, k1, lane & ~1);
  // the record's clear is stored by the same lane after the unit's publication (topk_unit_run's
  // rank path), not here: thread 0's release of claims_done (a MEMBAR.ALL.CTA) and the
  // publication's barriers do not wait for it
  return even ? k0 : p1;
}
__device__ __forceinline__ void
topk_select_rank(const uint32_t *__restrict__ keys_t, int count, int fb, int fe, uint8_t *scratch,
                 int tid, int lane, int warp, const TopkArgs &a, uint32_t &ack_peek,
                 bool dry = false, const uint8_t *rec = nullptr, uint32_t rec_tag = 0u,
                 bool *sel_out = nullptr, const uint32_t *head = nullptr,
                 uint32_t *head_seen = nullptr, uint32_t head_early = 0u,
                 uint32_t *claims_done = nullptr, uint32_t units = 0u) {
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int i = tid;
  const bool in = i < count;
  const bool member = in && radix_member(i, fp);
  unsigned long long mine = 0ull;
  uint32_t key;
  if (rec != nullptr) {
    // the records (the ACK words' peeks behind the first round's record loads)
    const uint32_t rk = rank_rec_key(rec, count, i, lane, rec_tag, dry, a, ack_peek);
    key = member ? rk : 0u;
  } else {
    key = member ? __ldcg(keys_t + i) : 0u;
    // the ACK words' peeks (threads 32..38) are issued behind the key load (relaxed loads, acquired
    // at the publication by topk_ack_acquire)
    ack_peek = dry ? 0u : topk_ack_peek(a, tid);
  }
  // thread 0's queue-head read (head: the caller's TOPK queue head) issued here, behind its own
  // record poll, instead of after the select: its round trip runs under the select's barriers and
  // scans, so the caller's claims_done test after the select does not hold thread 0, and with it
  // the publication's first consumer barrier, for the load. When thread 0's head read was issued at
  // the unit's start (head_early, topk_unit_run; its round trip ran under the record polls) and it
  // shows every unit claimed and the caller may end the CTA's claims (claims_done), that read is
  // thread 0's last claim-set access, so claims_done is released now, behind thread 0's record poll
  // and ahead of the select's barriers (before the publication's consumer barriers), and the server
  // lane's exit count runs under the select; otherwise the read behind the poll, released after the
  // select by the caller
  if (head != nullptr && tid == 0) {
    if (claims_done != nullptr && head_early >= units) {
      *head_seen = head_early;
      asm volatile("st.release.cta.shared::cta.u32 [%0], 1;" ::"r"(smem_u32(claims_done))
                   : "memory");
    } else {
      *head_seen = ld_relaxed_gpu(head);
    }
  }
  if (member)
    mine = (static_cast<unsigned long long>(key) << 32) | uint32_t(~uint32_t(i));
  // the ranks by buckets: 256 buckets of 2^shift keys from the smallest member key, monotone in the
  // key, so a member's rank is the members of the higher buckets (above) plus those above it in its
  // own: selected when above + its bucket's count <= fp.rank, not when above >= fp.rank; only the
  // one boundary bucket's members count their listed composites. The same ranks, the same selection
  // as counting the composites of all 256 ids.
  uint32_t *const bins = reinterpret_cast<uint32_t *>(scratch + kRankBktOff);
  uint32_t *const sufw = reinterpret_cast<uint32_t *>(scratch + kRankSufOff);
  uint32_t *const wv = reinterpret_cast<uint32_t *>(scratch + kRankWordsOff);
  const ulonglong2 *const list2 = reinterpret_cast<const ulonglong2 *>(scratch + kRankListOff);
  unsigned long long *const list = reinterpret_cast<unsigned long long *>(scratch + kRankListOff);
  {
    const uint32_t wmin = __reduce_min_sync(kFull, member ? key : 0xffffffffu);
    const uint32_t wmax = __reduce_max_sync(kFull, member ? key : 0u);
    if (lane == 0) {
      wv[warp] = wmin;
      wv[kConsumerWarps + warp] = wmax;
    }
  }
  bins[i] = 0u;
  if (i == 0)
    wv[3 * kConsumerWarps] = 0u; // the boundary list's count
  consumer_sync();
  // the warps' minima (words 0 .. 7) and maxima (words 8 .. 15) in four 16-B shared loads (wv:
  // kRankWordsOff, 16-B aligned, static_assert); the same extrema
  uint32_t wmn[kConsumerWarps], wmx[kConsumerWarps];
  {
    const uint4 a0 = *reinterpret_cast<const uint4 *>(wv),
                a1 = *reinterpret_cast<const uint4 *>(wv + 4),
                b0 = *reinterpret_cast<const uint4 *>(wv + kConsumerWarps),
                b1 = *reinterpret_cast<const uint4 *>(wv + kConsumerWarps + 4);
    wmn[0] = a0.x, wmn[1] = a0.y, wmn[2] = a0.z, wmn[3] = a0.w;
    wmn[4] = a1.x, wmn[5] = a1.y, wmn[6] = a1.z, wmn[7] = a1.w;
    wmx[0] = b0.x, wmx[1] = b0.y, wmx[2] = b0.z, wmx[3] = b0.w;
    wmx[4] = b1.x, wmx[5] = b1.y, wmx[6] = b1.z, wmx[7] = b1.w;
  }
  uint32_t gmin = 0xffffffffu, gmax = 0u;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const uint32_t lo = wmn[w], hi = wmx[w];
    gmin = lo < gmin ? lo : gmin;
    gmax = hi > gmax ? hi : gmax;
  }
  // gmin <= gmax whenever a member exists (only members use the buckets); range >> shift < 256
  const int shift = imax(0, 32 - __clz(int(gmax - gmin)) - 8);
  const int bkt = member ? int((key - gmin) >> shift) : 0;
  if (member)
    atomicAdd(&bins[bkt], 1u);
  consumer_sync();
  {
    // thread t: bucket t's in-warp inclusive suffix sum; lane 0: the warp's total
    const uint32_t v = bins[i];
    uint32_t sfx = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t n = __shfl_down_sync(kFull, sfx, o);
      if (lane + o < 32)
        sfx += n;
    }
    sufw[i] = sfx;
    if (lane == 0)
      wv[2 * kConsumerWarps + warp] = sfx;
  }
  consumer_sync();
  bool sel = false, bnd = false;
  int above = 0;
  if (member) {
    const int bw = bkt >> 5;
    const uint32_t nb = bins[bkt];
    uint32_t a = sufw[bkt] - nb;
    // the eight warp totals (words 16 .. 23, 16-B aligned: static_assert) in two 16-B shared loads;
    // the same sum
    const uint4 tw0 = *reinterpret_cast<const uint4 *>(wv + 2 * kConsumerWarps),
                tw1 = *reinterpret_cast<const uint4 *>(wv + 2 * kConsumerWarps + 4);
    const uint32_t tw[kConsumerWarps] = {tw0.x, tw0.y, tw0.z, tw0.w, tw1.x, tw1.y, tw1.z, tw1.w};
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      a += w > bw ? tw[w] : 0u;
    above = int(a);
    if (above + int(nb) <= fp.rank) {
      sel = true;
    } else if (above < fp.rank) {
      bnd = true;
      list[atomicAdd(&wv[3 * kConsumerWarps], 1u)] = mine;
    }
  } else if (in) {
    sel = !fp.select_forced; // a forced id of an unforced selection
  }
  consumer_sync();
  if (bnd) {
    // the boundary bucket's composites above mine (its m members listed; unique composites)
    const int m = int(wv[3 * kConsumerWarps]);
    int c0 = 0, c1 = 0;
#pragma unroll 2
    for (int j2 = 0; j2 < (m >> 1); ++j2) {
      const ulonglong2 v = list2[j2];
      c0 += v.x > mine ? 1 : 0;
      c1 += v.y > mine ? 1 : 0;
    }
    if ((m & 1) != 0)
      c0 += list[m - 1] > mine ? 1 : 0;
    sel = above + c0 + c1 < fp.rank;
  }
  // the caller orders the selection itself (topk_rank_publish: the ascending ids and the
  // publication's (owner, slot) order from the same ballots, one consumer barrier)
  if (sel_out != nullptr) {
    *sel_out = sel;
    return;
  }
  // the selected ids in ascending order from one ballot per warp (thread i holds id i): each warp's
  // count, one consumer barrier, the counts of the warps below and the lanes below
  const uint32_t bal = __ballot_sync(kFull, sel);
  if (lane == 0)
    wsum[warp] = uint32_t(__popc(bal));
  consumer_sync();
  uint32_t pre = uint32_t(__popc(bal & ((1u << lane) - 1u)));
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w)
    pre += w < warp ? wsum[w] : 0u;
  if (sel && pre < uint32_t(kTopK))
    ids[pre] = i;
  consumer_sync();
}

// All 256 consumer threads: the long-history select of one row (keys and group maxima in global
// memory); the ids land at scratch + kIdsOff.
__device__ __noinline__ void topk_select_streaming(const uint32_t *__restrict__ scores_t,
                                                   const uint32_t *__restrict__ sum_t, int count,
                                                   int fb, int fe, uint8_t *scratch, int tid,
                                                   int lane, int warp) {
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const StreamSumSeg gs = stream_sum_seg(count, warp);
  uint4 sv[kSumLoads];
  stream_sum_prefetch(sum_t, gs, lane, sv);
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  consumer_sync();
  if (needed == 0) {
    if (topk_stream_fast<true>(scores_t, sum_t, count, fp, needed, scratch, hist, whist, misc, ids,
                               gs, sv, tid, lane, warp))
      return;
  } else if (!fp.select_forced) {
    if (topk_stream_groupmax(scores_t, sum_t, count, fp, needed, scratch, hist, whist, misc, ids,
                             gs, sv, tid, lane, warp))
      return;
  }
  // Full-row passes: the 8-bit digit selections of the threshold from the row itself.
  consumer_sync();
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  consumer_sync();
  if (needed > 0) {
    topk_digit_hist(scores_t, count, fp, 24, 0u, hist, whist, tid, lane, warp);
    topk_select_digit(hist, needed, 24, misc, lane, warp);
    if (misc[2] < misc[3]) {
      topk_digit_hist(scores_t, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
    topk_refine(scores_t, count, fp, hist, whist, misc, tid, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  uint32_t local_sure = 0, local_equal = 0;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool equal = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(scores_t[i], thr, shift, sure, equal);
    local_sure += sure ? 1u : 0u;
    local_equal += equal ? 1u : 0u;
  }
  uint32_t total_sure, total_equal;
  const uint32_t pre_sure = block_excl_sum_u32(local_sure, total_sure, wsum, lane, warp);
  const uint32_t pre_equal = block_excl_sum_u32(local_equal, total_equal, wsum, lane, warp);
  int sb = int(pre_sure), eb = int(pre_equal);
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool equal = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(scores_t[i], thr, shift, sure, equal);
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : imin(eb, equal_needed));
    else if (equal && (take_all_equal || eb < equal_needed))
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK)
      ids[slot] = i;
    sb += sure ? 1 : 0;
    eb += equal ? 1 : 0;
  }
  consumer_sync();
}

// ---- the multi-request layer -------------------------------------------------------------------

struct TopkArgs {
  const uint32_t *keys;        // the private arena's key region (u32, request prefixes)
  uint32_t *coarse;            // [kNCap][256] coarse histogram rows
  uint32_t *fine;              // [kNCap][2048] compact fine histogram rows
  uint32_t *group_max;         // [kNCap][sum_stride] group-maximum rows
  int64_t sum_stride;          // u32 words per group-maximum row (the plan's)
  int32_t *ids;                // [kNCap][128] the selected blocks of every token
  int32_t *lengths;            // [kNCap]
  uint32_t *ticket_tok;        // [kNCap] quarter arrivals, reset by the fourth
  uint32_t *ready;             // [kReadyEntries] queue entries (unit + 1; 0: empty): not written
                               // (readiness from the SCORE ticket / stamp or, for a record request,
                               // the SCORE claim word, topk_unit_ready)
  uint32_t *head;              // queue head (claim word of the call)
  uint32_t *tail;              // queue tail (claim word of the call)
  const uint32_t *ticket_s;    // [kMaxB] SCORE arrivals of the call (reset by the last)
  const uint32_t *stamp_s;     // [kMaxB] = epoch: the request's SCORE units are stored
  const uint32_t *score_claim; // the call's SCORE claim word (read relaxed, record requests)
  uint32_t epoch;              // the call's epoch (stamp value)
  uint8_t *const *sel; // [m3ia::kWorld] rank p's main IA arena + kSelRec (p = 1 .. 7): the launch's
                       // own array (kernel parameter space), indexed per peer
  const uint32_t *acks; // rank0's control page + kAck: word p = the ACK of rank p
  uint32_t pub;         // the call's publication epoch (the records' tag)
  int force_begin, force_end;
  const uint8_t *dry_src; // a dry unit's row source (the layer's weight pages, plan constants)
};

// Thread 0: whether the TOPK units of the request at LPT position i may run: the request has no
// SCORE (every token trivial), or its SCORE units are all stored: its SCORE ticket holds every
// unit's arrival (each a release atomic of a CTA's ticket server behind the unit's key, count and
// group-maximum stores; reading the final value observes every one through the atomic chain) or,
// once the last arrival reset it, stamp_s[b] is the call's epoch. Relaxed loads; the caller
// fences (acquire) before the unit reads the request's rows.
// A record request (rec: the caller's score_rec_call; no streaming token and its last token's row
// of at most kRankMaxBlocks blocks, so every row of the request is a trivial or a rank-select row)
// is claimable once all of its SCORE units are claimed: the call's SCORE claim word (relaxed) at
// least unit_prefix[i + 1] (a call of at most kGrid units claims them with thread 0's atomicAdd in
// LPT order from unit 0). Its units read no datum of SCORE but the row's self-validating key
// records, each polled until it holds the call's epoch and kRecCheck (rank_rec_key: no acquire
// needed). Liveness: a CTA runs every SCORE unit it claimed before it takes any TOPK ticket
// (index_tail: SCORE first), so every claimed unit's records are stored by a resident CTA. A
// request whose every row is beyond the rank select (row 0 > kRankMaxBlocks: all of its units take
// the compact or streaming path) is claimable once all of its SCORE units are claimed as well (the
// same claim-word test); such a unit then waits for its request's SCORE completion itself
// (topk_request_wait, topk_unit_run's compact / streaming branch) before it reads a row SCORE
// wrote. Liveness: as for the record requests (every claimed SCORE unit is run by the resident CTA
// that claimed it before that CTA takes a TOPK ticket). The other requests keep the
// SCORE-completion test above.
__device__ __forceinline__ bool topk_request_ready(const TopkArgs &a, const BatchShape &s, int i,
                                                   bool rec) {
  const int b = s.lpt[i], past = s.past[b];
  if (!request_scored(past))
    return true;
  if (rec && !request_any_long(past) && token_blocks(past, kTokensPerRequest - 1) <= kRankMaxBlocks)
    return ld_relaxed_gpu(a.score_claim) >= uint32_t(s.unit_prefix[i + 1]);
  const uint32_t units = uint32_t(request_score_units(past, s.score_width));
  const uint32_t tk = ld_relaxed_gpu(a.ticket_s + b);
  const uint32_t st = ld_relaxed_gpu(a.stamp_s + b);
  const uint32_t cl = ld_relaxed_gpu(a.score_claim); // every SCORE unit claimed
  // only a request whose every row is beyond the rank select (row 0 has the fewest blocks: every
  // unit takes the compact or streaming path, whose topk_request_wait acquires the request's SCORE
  // completion); a request with a rank-select row outside a record call reads its keys behind the
  // claim's acquire, so it keeps the completion test
  return tk == units || st == a.epoch ||
         (token_blocks(past, 0) > kRankMaxBlocks && cl >= uint32_t(s.unit_prefix[i + 1]));
}
// thread 0 of a compact or streaming unit, before the unit reads a row SCORE wrote: its request's
// SCORE units all stored (the ticket / stamp test above, relaxed polls), then the acquire fence;
// the caller's consumer barrier follows
__device__ __forceinline__ void topk_request_wait(const TopkArgs &a, const BatchShape &s, int b) {
  const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
#pragma unroll 1
  for (;;) {
    const uint32_t tk = ld_relaxed_gpu(a.ticket_s + b);
    const uint32_t st = ld_relaxed_gpu(a.stamp_s + b);
    if (tk == units || st == a.epoch)
      break;
  }
  fence_acquire_gpu(); // relaxed loads + acquire fence: the acquire pattern
}
// Thread 0: whether TOPK unit u may run (its request's readiness, above).
__device__ __forceinline__ bool topk_unit_ready(const TopkArgs &a, const BatchShape &s, int u,
                                                bool rec) {
  return topk_request_ready(a, s, topk_request_pos(u), rec);
}

// All 256 consumer threads, one claim step of the TOPK units (tickets): a CTA without a pending
// ticket takes one (one atomicAdd on head, no retry) only when the unit at head is claimable: its
// request's SCORE is complete, or a record request's SCORE units are all claimed (rec: the caller's
// score_rec_call), or a compact / streaming request's (topk_unit_ready; unit ids are in LPT order
// with prefixes fixed by the call's shape, and ticket u is unit u, so this is the test head < tail
// on the units' fixed positions). The atomic may return a later ticket than the head it tested
// (another CTA took that one): a ticket of the same request as the tested head is returned at once,
// any other stays pending (`pending`, kept by thread 0) until its unit is claimable, and the CTA
// may not leave while it holds it. Returns the unit of a
// claimable ticket, kTopkNoneReady when there is none now, kTopkAllClaimed once every unit is
// claimed and no ticket is pending; *has_pending (all threads): a ticket is pending.
// hint (thread 0): a lower bound of the head read during the CTA's last unit (the head only
// grows: one atomicAdd per ticket); at least the call's unit count means every unit is claimed,
// without another look at the head.
constexpr int kTopkNoneReady = -1, kTopkAllClaimed = -2;
__device__ __forceinline__ int topk_claim(const TopkArgs &a, const BatchShape &s, int &pending,
                                          bool &has_pending, int tid, uint32_t hint, bool stay,
                                          uint32_t &claim_seq, int queue_units, bool rec) {
  // the result words double-buffered by the claim's parity (every consumer thread calls topk_claim
  // equally often): thread 0 writes slot par only after the barrier of the previous claim, which
  // every thread passes after its read of slot par ^ 1 two claims back, so one consumer barrier per
  // claim suffices
  __shared__ int s_unit[2], s_pending[2];
  const int par = int(claim_seq & 1u);
  ++claim_seq;
  if (tid == 0) {
    // the queue's units (every TOPK unit of the call)
    const uint32_t total = uint32_t(queue_units);
    int r = kTopkNoneReady;
#pragma unroll 1
    for (;;) {
      if (pending < 0) {
        // the head, then whether the head's unit is claimable: a ticket is taken only then
        const uint32_t h = hint >= total ? hint : ld_relaxed_gpu(a.head);
        if (h >= total) {
          r = kTopkAllClaimed;
          break;
        }
        const int ih = topk_request_pos(int(h)); // the head's request (LPT position)
        if (topk_request_ready(a, s, ih, rec)) {
          const uint32_t t = atomicAdd(a.head, 1u);
          if (t >= total) {
            r = kTopkAllClaimed;
            break;
          }
          // a unit of the request it just found claimable (the head's, or a later one of the same
          // request: a request's units are consecutive tickets, s.topk_prefix): no second readiness
          // test
          if (int(t) < kTokensPerRequest * (ih + 1)) { // = s.topk_prefix[ih + 1]
            fence_acquire_gpu(); // relaxed loads + acquire fence: the acquire pattern
            r = int(t);
            break;
          }
          pending = int(t);
        }
      }
      if (pending >= 0 && topk_unit_ready(a, s, pending, rec)) {
        fence_acquire_gpu(); // relaxed loads + acquire fence: the acquire pattern
        r = pending;
        pending = -1;
        break;
      }
      // stay (a late CTA, or a CTA holding a pending ticket): nothing else to run and it may not
      // leave, so it polls again here (no ticket is taken until the head's unit is claimable)
      if (!stay && pending < 0)
        break;
      // the next poll at once
    }
    s_unit[par] = r;
    s_pending[par] = pending >= 0;
  }
  consumer_sync();
  has_pending = s_pending[par] != 0;
  return s_unit[par];
}

// All 256 consumer threads: the token's selection records (ids: ascending ids, count of them) to
// the seven attention ranks.
// Threads 32..38 (warp 1), at the start of a token's last unit: the seven ACK words with relaxed
// loads (under the select; the publication's check uses them once the selection is done:
// topk_ack_acquire's fence acquires a word that allows the publication, a word that does not yet is
// polled again there with acquire loads).
constexpr int kAckTid0 = 32;
static_assert(kAckTid0 / 32 != kCoarseWarp && (kAckTid0 + m3ia::kWorld - 2) / 32 != kCoarseWarp,
              "the coarse select's warp holds no ACK thread (its peek's round trip stays off the "
              "coarse select)");
// The peek is a relaxed sys-scope load (an acquire load would hold every later memory operation of
// its thread, so warp 1 would stall for the ACK word's round trip at the unit's start, ahead of its
// first barrier). Its acquire is the peeking thread's own fence.acquire.sys (topk_ack_acquire: on
// the non-rank paths right after the select, ahead of the row clears; on the rank path before the
// barrier that precedes the record stores), or the acquire polls when the peek did not allow the
// publication: the relaxed-load-then-fence form of the same acquire, on the same thread, ordered
// before the same record stores.
__device__ __forceinline__ uint32_t topk_ack_peek(const TopkArgs &a, int tid) {
  uint32_t v = 0u;
  if (tid >= kAckTid0 && tid < kAckTid0 + m3ia::kWorld - 1)
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(a.acks + (tid - kAckTid0) + 1)
                 : "memory");
  return v;
}
// The ACK threads (32 .. 38) of a real unit, before the barrier that precedes the record stores: a
// peek that allows the publication is acquired by the fence (it follows the peek's relaxed load in
// program order); otherwise the word is polled with acquire loads until it allows it (the last of
// them is the acquire). kAckAcquired marks an ACK thread whose peek allowed the publication and
// that executed the acquire fence already (topk_ack_acquire_early): no ACK word holds it
// (publish_allowed(v, pub) needs v = pub - 1 and pub = publication_of_ticket(..) >= 1)
constexpr uint32_t kAckAcquired = 0xFFFFFFFFu;
static_assert(m3ia::publication_of_ticket(0u) >= 1u &&
                  m3ia::publication_of_ticket(0xFFFFFFFFu) >= 1u,
              "pub >= 1, so no allowed ACK value equals kAckAcquired");
// An ACK thread (32 .. 38) of a real unit whose relaxed peek already allows the publication
// executes the acquire fence right after the peek (it follows the peek's load in program order, as
// in topk_ack_acquire) instead of just before the publication's last consumer barrier, so the
// fence's latency runs under the unit's record polls (rank path) or staging (compact path) instead
// of on the publication's critical path; the barriers before the record stores still order it
// before them. Returns kAckAcquired then (topk_ack_acquire does nothing more), else the peek.
__device__ __forceinline__ uint32_t topk_ack_acquire_early(const TopkArgs &a, int tid,
                                                           uint32_t ack_peek, bool dry) {
  if (tid >= kAckTid0 && tid < kAckTid0 + m3ia::kWorld - 1 && !dry &&
      m3ia::publish_allowed(ack_peek, a.pub)) {
    asm volatile("fence.acquire.sys;" ::: "memory");
    return kAckAcquired;
  }
  return ack_peek;
}
__device__ __forceinline__ void topk_ack_acquire(const TopkArgs &a, int tid, uint32_t ack_peek,
                                                 bool dry) {
  if (tid >= kAckTid0 && tid < kAckTid0 + m3ia::kWorld - 1 && !dry && ack_peek != kAckAcquired) {
    if (m3ia::publish_allowed(ack_peek, a.pub)) {
      asm volatile("fence.acquire.sys;" ::: "memory");
    } else {
      uint32_t previous;
      do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(previous)
                     : "l"(a.acks + (tid - kAckTid0) + 1)
                     : "memory");
      } while (!m3ia::publish_allowed(previous, a.pub));
    }
  }
}
// st_rec (16-B relaxed sys-scope record store) under a predicate: on false the instruction is
// executed and stores nothing. A dry unit runs the records' publication with on = false instead of
// branching around it, so that code enters the L2 with the rest of the path
__device__ __forceinline__ void st_rec_on(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                          uint32_t w3, bool on) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .pred p;\n\t.reg .b128 r;\n\tsetp.ne.u32 p, %3, 0;\n\t"
               "mov.b128 r, {%1, %2};\n\t@p st.relaxed.sys.global.b128 [%0], r;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi), "r"(on ? 1u : 0u)
               : "memory");
}
__device__ __forceinline__ void topk_publish(const TopkArgs &a, const int *ids, int count,
                                             int blocks, int tok, uint8_t *scratch, int tid,
                                             uint32_t ack_peek, bool dry = false,
                                             bool acquired = false) {
  auto *keys = reinterpret_cast<uint32_t *>(scratch + kPublishOff);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  static_assert(kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kIdsOff, "publication scratch");
  const int id = tid < count ? ids[tid] : -1;
  // the seven attention ranks' selection regions (the launch's pointer array, static indices),
  // loaded by the record threads now, so their loads overlap the ordering below instead of running
  // one after another in the store loop
  uint8_t *selp[m3ia::kWorld - 1];
  if (tid < m3ia::arena::kSelRecPerTok) {
#pragma unroll
    for (int peer = 1; peer < m3ia::kWorld; ++peer)
      selp[peer - 1] = a.sel[peer];
  }
  // the slot's previous selection has been read by every attention rank: threads 32..38 peeked at
  // the ACK words at the unit's start (topk_ack_peek, relaxed) and acquire them now
  // (topk_ack_acquire: the fence after an allowing peek, else acquire polls until the word allows
  // the publication), unless they did so after the unit's select (acquired, topk_unit_run). The
  // records follow the barriers below.
  if (!acquired)
    topk_ack_acquire(a, tid, ack_peek, dry);
  // stable (owner, slot) order of the ids: owner = id % kWorld, slot = id / kWorld, and the ids are
  // ascending, so the order is a stable partition by owner: the rank of entry t is the number of
  // entries of a smaller owner plus the entries of its owner before t (warp t / 32 counts its
  // lanes per owner; the order and counts of the single-request stack's publish_selection,
  // ia_moe_q8_tp7/csrc/src/indexer_kernel.cu)
  static_assert(m3ia::kWorld == 8 && kTopK == 4 * 32, "eight owners, four warps of entries");
  int *wcnt = reinterpret_cast<int *>(keys); // [4 warps][8 owners]
  static_assert(4 * m3ia::kWorld <= kTopK, "wcnt in the keys words");
  if (tid < 4 * m3ia::kWorld)
    wcnt[tid] = 0;
  if (tid < 132)
    slots[tid] = 0;
  consumer_sync();
  const int own = id >= 0 ? m3ia::arena::sel_owner(id) : -1;
  int before = 0;
  if (tid < kTopK) {
    // the lanes of the warp with the thread's owner by one ballot per owner (no MATCH.ANY over up
    // to nine distinct values); the same mask for every thread with an owner (a thread without one,
    // own < 0, uses neither mask nor position)
    unsigned same = 0u;
#pragma unroll
    for (int o = 0; o < m3ia::kWorld; ++o) {
      const unsigned bo = __ballot_sync(kFull, own == o);
      same = own == o ? bo : same;
    }
    before = __popc(same & ((1u << (tid & 31)) - 1u));
    if (own >= 0 && before == 0)
      wcnt[(tid >> 5) * m3ia::kWorld + own] = __popc(same);
  }
  consumer_sync();
  // a scan of the 32 counts in (owner, warp) order: lane 4 o + w holds the entries of owner o in
  // warp w; its exclusive prefix is the number of entries ahead of that group in the stable (owner,
  // slot) order (every entry of a smaller owner, then the owner's entries of the earlier warps),
  // the owners' counts are the groups' sums. Every entry warp (warps 0 .. 3, tid < kTopK) runs that
  // scan itself in registers and an entry thread takes its group's base by a shuffle from lane 4
  // own + its warp, so the slot stores need no barrier ahead of them; warp 0 stores the owners'
  // counts for the head record (read after the barrier below).
  if (tid < kTopK) {
    const int lane = tid & 31, o = lane >> 2, w = lane & 3;
    const int v = wcnt[w * m3ia::kWorld + o];
    int incl = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int q = __shfl_up_sync(kFull, incl, d);
      if (lane >= d)
        incl += q;
    }
    const int ahead = incl - v;
    const int first = __shfl_sync(kFull, ahead, lane & ~3); // the owner's first group
    if (warp_of(tid) == 0 && w == 3)
      counts[o] = uint32_t(incl - first);
    const int base = __shfl_sync(kFull, ahead, own >= 0 ? own * 4 + (tid >> 5) : 0);
    if (own >= 0)
      slots[before + base] = uint16_t(m3ia::arena::sel_slot(id));
  }
  consumer_sync();
  if (tid < m3ia::arena::kSelRecPerTok) { // dry runs it with the stores off
    uint32_t w0, w1, w2;
    if (tid == 0) {
      w0 = counts[0] | (counts[1] << 8) | (counts[2] << 16) | (counts[3] << 24);
      w1 = counts[4] | (counts[5] << 8) | (counts[6] << 16) | (counts[7] << 24);
      w2 = m3ia::arena::sel_head_word2(count, blocks);
    } else {
      const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (tid - 1));
      w0 = words[0];
      w1 = words[1];
      w2 = words[2];
    }
#pragma unroll
    for (int peer = 1; peer < m3ia::kWorld; ++peer)
      st_rec_on(selp[peer - 1] + (size_t(tok) * m3ia::arena::kSelRecPerTok + tid) * 16, w0, w1, w2,
                a.pub, !dry);
  }
  // no closing barrier: the record threads' reads of the counts and slots precede the next write to
  // this scratch, which follows the next claim's (or SCORE step's) consumer barriers (behind every
  // thread's fence.proxy.async.shared::cta at the unit's end)
}

// All 256 consumer threads, a rank-select row after topk_select_rank (thread i holds block i, sel:
// selected; every thread's rank loop precedes the first barrier below): the ascending ids and the
// publication of topk_publish from one ballot per warp. Block 32 w + l has owner l mod 8
// (sel_owner, kWorld = 8 divides 32), so a warp's ballot gives its selected count and its count per
// owner (the lanes l = o mod 8); behind one consumer barrier every selected thread takes its
// ascending position (the selected blocks below it: the counts of the warps below and its warp's
// lanes below) and its (owner, slot) position (the blocks of every smaller owner, then its owner's
// blocks below it: ascending ids within an owner are ascending slots), stores its id at the first
// and its slot at the second; warp 0 stores the owners' counts; then the ACK wait, one more barrier
// and the records, as topk_publish. The same ids, length, counts, slots and records as
// topk_select_rank's compaction plus topk_publish (positions from the same counts: the stable
// (owner, slot) partition of the ascending ids). Taken when the selected count equals the row's
// selection count (every rank-select row selects kTopK of more than kTrivialMaxBlocks blocks);
// otherwise that compaction and topk_publish themselves.
// topk_rank_publish's path when the selected count differs from the row's selection count:
// topk_select_rank's compaction, the ids and length, then topk_publish; out of line, its arguments
// by value
__device__ __noinline__ void topk_rank_publish_slow(const TopkArgs a, bool sel, uint32_t pre,
                                                    int count, int blocks, int tok, int *ids_g,
                                                    int *len_g, uint8_t *scratch, int tid,
                                                    uint32_t ack_peek, bool dry) {
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  if (sel && pre < uint32_t(kTopK))
    ids[pre] = tid;
  consumer_sync();
  if (!dry) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid];
    if (tid == 0)
      *len_g = kTopK;
  }
  topk_publish(a, ids, count, blocks, tok, scratch, tid, ack_peek, dry);
}
__device__ __forceinline__ void topk_rank_publish(const TopkArgs &a, bool sel, int count,
                                                  int blocks, int tok, int *ids_g, int *len_g,
                                                  uint8_t *scratch, int tid, int lane, int warp,
                                                  uint32_t ack_peek, bool dry) {
  static_assert(m3ia::kWorld == 8 && kConsumerWarps == 8 && kConsumerThreads == 256 &&
                    kRankMaxBlocks == kConsumerThreads && kTopK == 128,
                "owner lane mod 8, eight warps, one block per thread");
  static_assert(kHistOff >= kRankListOff + kConsumerThreads * 8 && kRankListOff % 16 == 0 &&
                    kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kRankBktOff &&
                    kHistOff + 64 * 4 <= kWHistOff,
                "the per-warp owner counts in the histogram words and the publication scratch "
                "below the rank select's bucket area (no rank-select read of either)");
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(scratch + kMiscOff) + 8;
  uint32_t *ocnt = reinterpret_cast<uint32_t *>(scratch + kHistOff); // [8 owners][8 warps]
  uint8_t *selp[m3ia::kWorld - 1];
  if (tid < m3ia::arena::kSelRecPerTok) {
#pragma unroll
    for (int peer = 1; peer < m3ia::kWorld; ++peer)
      selp[peer - 1] = a.sel[peer];
  }
  const uint32_t bal = __ballot_sync(kFull, sel);
  const uint32_t omask = 0x01010101u << (lane & 7); // the warp's lanes of owner lane mod 8
  if (lane == 0)
    wsum[warp] = uint32_t(__popc(bal));
  // the owner counts owner-major (ocnt[owner][warp]), so lane o reads its owner's eight warp
  // counts, and every thread the eight warp totals, in two 16-B shared loads each; the same counts
  // and sums
  if (lane < 8)
    ocnt[lane * 8 + warp] = uint32_t(__popc(bal & omask));
  consumer_sync();
  const uint32_t lt = (1u << lane) - 1u;
  uint32_t pre = uint32_t(__popc(bal & lt)), total = 0u;
  {
    const uint4 t0 = *reinterpret_cast<const uint4 *>(wsum),
                t1 = *reinterpret_cast<const uint4 *>(wsum + 4);
    const uint32_t tv[kConsumerWarps] = {t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w};
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      pre += w < warp ? tv[w] : 0u;
      total += tv[w];
    }
  }
  // lane o < 8: owner o's blocks in every warp (S) and in the warps below (P); the owners below o
  // by an inclusive scan over lanes 0 .. 7 (a lane's sources are lanes below it)
  uint32_t S = 0u, P = 0u;
  if (lane < 8) {
    const uint4 c0 = *reinterpret_cast<const uint4 *>(ocnt + lane * 8),
                c1 = *reinterpret_cast<const uint4 *>(ocnt + lane * 8 + 4);
    const uint32_t cv[kConsumerWarps] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      S += cv[w];
      P += w < warp ? cv[w] : 0u;
    }
  }
  uint32_t incl = S;
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) {
    const uint32_t q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  const uint32_t base = __shfl_sync(kFull, incl - S + P, lane & 7);
  if (total == uint32_t(count)) { // CTA-uniform
    auto *pkeys = reinterpret_cast<uint32_t *>(scratch + kPublishOff);
    auto *counts = pkeys + kTopK;
    auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
    static_assert(kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kIdsOff, "publication scratch");
    if (sel) {
      if (!dry)
        ids_g[pre] = tid;
      slots[base + uint32_t(__popc(bal & omask & lt))] = uint16_t(m3ia::arena::sel_slot(tid));
    }
    if (warp == 0 && lane < 8)
      counts[lane] = S;
    if (tid >= count && tid < 132)
      slots[tid] = 0; // the records' entries beyond the selection
    if (tid == 0 && !dry)
      *len_g = kTopK;
    // the ACK words (threads 32 .. 38 peeked at them at the unit's start, topk_ack_peek), acquired
    // as in topk_publish (topk_ack_acquire) before the barrier below, unless the thread's peek was
    // acquired already under the record polls (kAckAcquired, nothing to do here)
    topk_ack_acquire(a, tid, ack_peek, dry);
    consumer_sync();
    if (tid < m3ia::arena::kSelRecPerTok) { // dry runs it with the stores off
      uint32_t w0, w1, w2;
      if (tid == 0) {
        w0 = counts[0] | (counts[1] << 8) | (counts[2] << 16) | (counts[3] << 24);
        w1 = counts[4] | (counts[5] << 8) | (counts[6] << 16) | (counts[7] << 24);
        w2 = m3ia::arena::sel_head_word2(count, blocks);
      } else {
        const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (tid - 1));
        w0 = words[0];
        w1 = words[1];
        w2 = words[2];
      }
#pragma unroll
      for (int peer = 1; peer < m3ia::kWorld; ++peer)
        st_rec_on(selp[peer - 1] + (size_t(tok) * m3ia::arena::kSelRecPerTok + tid) * 16, w0, w1,
                  w2, a.pub, !dry);
    }
    // no closing barrier (as topk_publish): the next write to this scratch follows the next claim's
    // or SCORE step's consumer barriers
  } else {
    // out of line (topk_rank_publish_slow): no rank-select row of the segment's calls takes it
    // (each selects kTopK = its selection count), so the common path above runs straight into the
    // unit's end in the binary (one far jump fewer on a cold SM); the same code and values
    topk_rank_publish_slow(a, sel, pre, count, blocks, tok, ids_g, len_g, scratch, tid, ack_peek,
                           dry);
  }
}

// All 256 consumer threads: clear the rows SCORE wrote for token t of request b.
__device__ __forceinline__ void topk_clear_rows(const TopkArgs &a, int past, int t, int tok,
                                                int tid) {
  if (topk_clears_hist(past, t)) {
    a.coarse[size_t(tok) * kCoarseBins + tid] = 0u;
    uint4 *f = reinterpret_cast<uint4 *>(a.fine + size_t(tok) * kFineCompactBins);
    f[tid] = make_uint4(0u, 0u, 0u, 0u);
    f[tid + kConsumerThreads] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (topk_clears_group_max(past)) {
    uint32_t *g = a.group_max + size_t(tok) * size_t(a.sum_stride);
#pragma unroll 1
    for (int i = tid; i < m3batch::group_stride(past); i += kConsumerThreads)
      g[i] = 0u;
  }
  static_assert(kCoarseBins == kConsumerThreads && kFineCompactBins == 8 * kConsumerThreads,
                "one coarse bin and eight fine bins per thread");
}

// All 256 consumer threads: TOPK unit u of the call; publishes and clears once the token's last
// unit is done. bar: the CTA's mbarrier (topk_cta_init), parity: its phase, advanced here.
// head_seen (thread 0): the queue head, read under the unit after thread 0's last fence before it
// (on the rank path inside topk_select_rank behind thread 0's record poll, or at the rank unit's
// start when claims_done is passed, tested behind that poll; on the compact path inside topk_select
// behind its staging; else after the select); the claims_done test is its first use (a lower bound
// of the head: it only grows). dry (a code warm-up; the caller runs only rank-select units dry,
// which read no histogram row): the unit's path run on the layer's weight pages (a.dry_src: plan
// constants) in place of the token's key row, without the ACK words, the id / length / record
// stores and the row clears: the instructions of the path enter the L2 (the kernel's code is cold
// at the call's start) and no global word changes.
static_assert(policy::kTopkSplitMaxTokens < kTokensPerRequest * m3batch::seg::ThisRange::kBMin,
              "no call of the segment takes the quarter TOPK path");
// cta_last: a unit after which no bulk copy of the CTA writes the op scratch ends without the
// trailing fence.proxy.async.shared::cta. index_tail passes false for every unit (a claimed unit
// may be followed by another unit's copies into the op scratch), so every unit keeps the fence.
__device__ __forceinline__ void topk_unit_run(const TopkArgs &a, const BatchShape &s, int u,
                                              uint8_t *scratch, uint32_t bar, uint32_t &parity,
                                              int tid, uint32_t &head_seen, bool dry = false,
                                              bool rec = false, bool cta_last = false,
                                              uint32_t *claims_done = nullptr) {
  __shared__ int s_last;
  const int lane = tid & 31, warp = tid >> 5;
  const TopkUnit tu = topk_unit_decode(s, u);
  const int b = tu.request, tok = tu.token, t = tok - kTokensPerRequest * b, past = s.past[b];
  const int C = token_blocks(past, t);
  int *ids_g = a.ids + size_t(tok) * kTopK;
  int *len_g = a.lengths + tok;
  const uint32_t *keys_t =
      dry ? reinterpret_cast<const uint32_t *>(a.dry_src)
          : a.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
  const uint32_t *ghist = a.coarse + size_t(tok) * kCoarseBins;
  const uint32_t *fine_t = a.fine + size_t(tok) * kFineCompactBins;
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff); // the token's ids for the records
  bool last = true;
  // the rank select loads the ACK words behind its key load (topk_select_rank); the other paths
  // here, under their staging / selection
  const bool rank_path = tu.path == kPathCompact && C <= kRankMaxBlocks;
  uint32_t ack_peek = rank_path || dry ? 0u : topk_ack_peek(a, tid);
  if (!rank_path) // the acquire under the unit's staging (the rank path's: in rank_rec_key)
    ack_peek = topk_ack_acquire_early(a, tid, ack_peek, dry);
  // the rank select first: the rank-select units, whose code runs cold once per SM on their call's
  // critical path, follow the unit's decode directly; the other paths below (the same tests, in the
  // same order). The placement is the CUDA 13.4 toolchain's layout of this order: a compiler change
  // needs a performance re-check
  if (rank_path) {
    // thread 0: the queue head for the CTA's next claim, read under the select (no fence of thread
    // 0 follows in the select: its records are relaxed stores), so a CTA whose unit found every
    // unit claimed leaves without another head round trip; read inside topk_select_rank behind
    // thread 0's own record poll; when the caller may end the CTA's claims, issued at the unit's
    // start instead (head_early below) and, when it shows every unit claimed, claims_done released
    // behind the record poll (the later read then not made). In a record call (rec: the caller's
    // score_rec_call) the row's keys come from its key records (the token's fine histogram words; a
    // dry unit: the weight pages)
    const uint8_t *rec_t =
        !rec  ? nullptr
        : dry ? a.dry_src
              : reinterpret_cast<const uint8_t *>(a.fine + size_t(tok) * kFineCompactBins);
    // the selection flags, then the fused compaction and publication (the row clears first, in
    // topk_unit_run's order)
    bool sel = false;
    // thread 0's queue-head read issued here, at the unit's start, when the caller may end the
    // CTA's claims (claims_done): its round trip runs under the record polls, and topk_select_rank
    // releases claims_done behind thread 0's record poll when it shows every unit claimed (else the
    // read behind the poll)
    const uint32_t units = uint32_t(s.topk_units);
    const uint32_t head_early =
        tid == 0 && claims_done != nullptr && !dry ? ld_relaxed_gpu(a.head) : 0u;
    // thread 0's queue-head read is made inside the select, behind its record poll
    topk_select_rank(keys_t, C, a.force_begin, a.force_end, scratch, tid, lane, warp, a, ack_peek,
                     dry, rec_t, a.epoch, &sel, a.head, &head_seen, head_early, claims_done, units);
    // claims_done (the caller's: the CTA's SCORE claims are over and it holds no pending ticket): a
    // head at or past the unit count is thread 0's last claim-set access (its next claim takes the
    // hint, no head read), so its server lane may count the CTA's exit now (unless topk_select_rank
    // released it already, from head_early)
    if (tid == 0 && claims_done != nullptr && head_early < units && head_seen >= units)
      asm volatile("st.release.cta.shared::cta.u32 [%0], 1;" ::"r"(smem_u32(claims_done))
                   : "memory");
    if (!dry)
      topk_clear_rows(a, past, t, tok, tid);
    topk_rank_publish(a, sel, m3batch::selection_count(past, t), C, tok, ids_g, len_g, scratch, tid,
                      lane, warp, ack_peek, dry);
    // each record the unit read valid cleared now, by the lane that read it (lane 2 m of record m,
    // as rank_rec_key polled it): the row's words are zero again before the call ends (the call's
    // later calls of other B count fine histograms into them); its only reader is this unit, which
    // read it valid before the select (a clear right after that read would make thread 0's release
    // before the publication wait for the store)
    if (!dry && rec_t != nullptr && (tid & 1) == 0 && (tid & ~1) < C)
      st_rec_gpu(const_cast<uint8_t *>(rec_t) + size_t(tid >> 1) * 16u, 0u, 0u, 0u, 0u);
    // once the unit's head read ended the CTA's claims (claims_done set by thread 0 before the
    // publication's consumer barriers, read behind them; a thread that reads it 0 fences), no bulk
    // copy of the CTA follows (no SCORE unit, no TOPK unit, an exit path without copies): the unit
    // ends without the trailing fence (its MEMBAR would wait for the unit's global stores)
    if (!cta_last &&
        !(claims_done != nullptr && *reinterpret_cast<volatile uint32_t *>(claims_done) != 0u))
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    return;
  }
  // a compact or streaming unit may have been claimed once its request's SCORE units were all
  // claimed (topk_request_ready): thread 0 awaits and acquires the request's SCORE completion, then
  // the consumer barrier orders every consumer's reads of its rows after it
  if (tu.path != kPathTrivial && !dry) {
    if (tid == 0)
      topk_request_wait(a, s, b);
    consumer_sync();
  }
  if (tu.path == kPathTrivial) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid] = tid < C ? tid : -1;
    if (tid == 0)
      *len_g = C;
    consumer_sync();
  } else if (tu.path == kPathStreaming) {
    topk_select_streaming(keys_t, a.group_max + size_t(tok) * size_t(a.sum_stride), C,
                          a.force_begin, a.force_end, scratch, tid, lane, warp);
  } else if (tu.path == kPathCompact) {
    topk_select(keys_t, ghist, fine_t, C, a.force_begin, a.force_end, scratch, bar, parity, tid,
                lane, warp, &head_seen, a.head, claims_done, uint32_t(s.topk_units));
    parity ^= 1u;
  } else {
    // the quarter path (topk_split: calls of at most kTopkSplitMaxTokens tokens) is no path of this
    // segment's calls (static_assert below); its code is not instantiated
    __trap();
  }
  // the ACK words' acquire (threads 32 .. 38: the fence after their allowing peek of the unit's
  // start, else their acquire polls) right after the select, ahead of the row clears below: the
  // fence.acquire.sys does not wait behind those clears' stores (a counted row's coarse and fine
  // histogram rows, 9 KiB per token); topk_publish then skips it (acquired). Still after the peek
  // on each thread, and before the consumer barriers that precede the record stores
  topk_ack_acquire(a, tid, ack_peek, dry);
  // thread 0: the queue head for the CTA's next claim (a lower bound: the head only grows), read
  // here on the trivial and streaming paths; the compact select read it right behind its staging
  // (topk_select), so the claims_done test below does not wait for the load
  if (tid == 0 && tu.path != kPathCompact)
    head_seen = ld_relaxed_gpu(a.head);
  // the compact path released it inside topk_select, behind its digit selects
  if (tid == 0 && tu.path != kPathCompact && claims_done != nullptr &&
      head_seen >= uint32_t(s.topk_units))
    asm volatile("st.release.cta.shared::cta.u32 [%0], 1;" ::"r"(smem_u32(claims_done)) : "memory");
  // the token's rows SCORE counted (histograms, group maxima) cleared as soon as the select
  // consumed them, so their stores drain under the publication instead of after it at the CTA's
  // exit; the select's reads of them precede this point (the coarse row's loads before the staging
  // barrier, the fine row's and the keys' bulk copies completed on the CTA's mbarrier, the
  // streaming select's group-maximum reads before its last consumer barrier), the unit is their
  // only reader in the call, and every unit of the segment's calls is a token's last unit (no
  // quarter path: static_assert above)
  if (!dry)
    topk_clear_rows(a, past, t, tok, tid);
  if ((tu.path == kPathStreaming || tu.path == kPathCompact) && !dry) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid];
    if (tid == 0)
      *len_g = kTopK;
  }
  // every consumer thread orders the unit's generic shared-memory stores (staged keys of the rank
  // select, histogram / select words, ids, the publication's counts and slots) before the
  // async-proxy writes of the CTA's next bulk copies into the same op scratch (the next unit's
  // staging or SCORE copies, each behind at least one consumer barrier: topk_claim's or the SCORE
  // step's)
  if (!last) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    return;
  }
  topk_publish(a, ids, m3batch::selection_count(past, t), C, tok, scratch, tid, ack_peek, dry,
               true); // acquired after the select
  // as on the rank path (claims_done read behind topk_publish's consumer barriers)
  if (!cta_last &&
      !(claims_done != nullptr && *reinterpret_cast<volatile uint32_t *>(claims_done) != 0u))
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// One thread per CTA, before the first unit: the CTA's TOPK mbarrier (parity 0 next).
__device__ __forceinline__ void topk_cta_init(uint64_t *bar) {
  mbar_init(smem_u32(bar), 1);
  mbar_init(smem_u32(bar + 1), 1); // the key row's (kKeyBar bytes above)
  mbar_fence_init();
}

} // namespace topk
} // namespace m3idxb
