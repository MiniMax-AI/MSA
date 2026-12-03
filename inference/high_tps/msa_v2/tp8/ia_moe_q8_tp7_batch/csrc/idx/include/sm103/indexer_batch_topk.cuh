#pragma once
// TOPK of the rank-0 multi-request index kernel: the 128 selected blocks of every token and their
// selection records to the seven attention ranks.
// Units (indexer_batch_shape.cuh topk_unit_decode, LPT request order, a request's streaming tokens
// first): per token t of request b with C = row_blocks(past_b, t) visible blocks
//   trivial   C <= 128: ids 0 .. C - 1;
//   compact   128 < C <= 8192: the two-level radix select over SCORE's coarse (key >> 24) and
//             compact fine ((key >> 16) & 2047) histograms of the row, the fine row re-counted from
//             the keys when two coarse digits alias in it, then the refinement over the keys;
//   quarter   4096 <= C <= 8192 and the split policy: four units, each refines the whole row and
//             places the ids of its quarter of the id range;
//   streaming C > 8192: the long-history select over SCORE's group maxima (one per 16 blocks),
//             the full-row passes as its fallback.
// The selection arithmetic, the forced windows (force_begin / force_end) and the id order
// (ascending) are those of the single-request stack (topk_select, topk_select_quarter,
// topk_select_streaming and their helpers, ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh,
// reproduced below); only the row addresses are per request: keys at the key region +
// key_prefix[b] + t * score_stride(past_b), histograms, group maxima, ids and lengths by token.
// Ready queue: the last SCORE arrival of request b (or the call's entry for a request without
// SCORE) reserves its TOPK units at the tail and stores each entry (unit + 1) with a release; a
// worker takes a ticket h = atomicAdd(head) while head < tail (one atomic per claim, no retry),
// runs the unit once entry h is stored and clears it; until then the ticket is pending and the
// worker does other work. A request's entries follow its SCORE completion, so a claimed unit
// never waits for SCORE; every entry of a call is claimed and cleared within the call.
// Publication: the last unit of a token (the fourth arrival on its token ticket for quarters)
// checks the seven ACKs (ACK == pub - 1), ranks the ids by (owner, slot) and stores the token's
// 23 records (tag pub) into every attention rank's selection region; then it clears the rows
// SCORE counted for the token (histograms of the counted tokens, group maxima of an any-long
// request).
// Shared memory (op scratch): keys [0, 64 KiB), the histograms, ids and words of the select, the
// fine-row stage at 76 KiB (84 KiB in all); one mbarrier per CTA (topk_cta_init) whose parity the
// caller carries across units. No SCORE bulk copy may be in flight into the op scratch while a
// unit runs.
#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_sync.cuh"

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
constexpr uint32_t kFineCompactTokBytes = uint32_t(kFineCompactBins) * 4u;
constexpr uint32_t kFineStageOff = 76u * 1024u;
constexpr uint32_t kPublishOff = 0; // publication scratch: keys [128], counts [8], slots [132]
static_assert(kScratchEnd <= kFineStageOff && kFineStageOff % 1024u == 0u &&
                  kFineStageOff + kFineCompactTokBytes <= m3ia::kOpScratchBytes,
              "the select words and the fine stage fit the op scratch");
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
  int c[8], tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    c[j] = hist[255 - 8 * lane - j];
    tot += c[j];
  }
  int incl = tot;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  const int wl = __ffs(__ballot_sync(kFull, incl >= rank)) - 1;
  int r = rank - (__shfl_sync(kFull, incl, wl) - __shfl_sync(kFull, tot, wl));
  int digit = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int cj = __shfl_sync(kFull, c[j], wl);
    if (digit < 0) {
      if (r <= cj)
        digit = 255 - 8 * wl - j;
      else
        r -= cj;
    }
  }
  out_digit = digit;
  out_rank = r;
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

// Extended rows (C > kIdxLongMinBlocks), one CTA per token.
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
// A unit's SCORE input is complete when the unit is claimed from the ready queue (its request's
// SCORE completion enqueued it); the CTA's mbarrier is reused across units at the caller's parity.

__device__ __forceinline__ void
topk_pass12_compact(const uint32_t *__restrict__ ghist, const uint32_t *row, int count,
                    const ForcePlan &fp, int needed, uint8_t *scratch, int *hist, int *whist,
                    int *misc, uint32_t bar, uint32_t parity, int tid, int lane, int warp) {
  if (warp == 0 && needed > 0) {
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
      const int *frow =
          reinterpret_cast<const int *>(scratch + kFineStageOff) + ((misc[0] & 7) << 8);
      topk_select_digit(frow, misc[2], 16, misc, lane, warp);
    } else {
      topk_digit_hist(row, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
  }
}

// One thread (tid 0): the select words, then the keys and the compact fine row into shared memory.
__device__ __forceinline__ void topk_stage_compact(const uint32_t *keys_t, const uint32_t *fine_t,
                                                   int count, int needed, uint8_t *scratch,
                                                   int *misc, uint32_t bar) {
  misc[0] = 0;
  misc[1] = 16;
  misc[2] = needed;
  misc[3] = 0;
  misc[5] = 0;
  misc[26] = 0;
  misc[27] = 0;
  fence_proxy_async_global();
  const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
  mbar_arrive_expect_tx(bar, bytes + kFineCompactTokBytes);
  bulk_g2s(smem_u32(scratch + kKeysOff), keys_t, bytes, bar);
  bulk_g2s(smem_u32(scratch + kFineStageOff), fine_t, kFineCompactTokBytes, bar);
}

// All 256 consumer threads: the compact select of one row; the ids land at scratch + kIdsOff.
__device__ __forceinline__ void topk_select(const uint32_t *__restrict__ keys_t,
                                            const uint32_t *__restrict__ ghist,
                                            const uint32_t *__restrict__ fine_t, int count, int fb,
                                            int fe, uint8_t *scratch, uint32_t bar, uint32_t parity,
                                            int tid, int lane, int warp) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  if (tid == 0)
    topk_stage_compact(keys_t, fine_t, count, needed, scratch, misc, bar);
  // the words above precede warp 0's select (lane 0 is tid 0)
  __syncwarp();
  topk_pass12_compact(ghist, row, count, fp, needed, scratch, hist, whist, misc, bar, parity, tid,
                      lane, warp);
  if (needed > 0)
    topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  uint32_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(row[i], thr, shift, sure, eq);
    const uint32_t bit = 1u << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  const uint32_t packed = (uint32_t(__popc(sure_mask)) << 16) | uint32_t(__popc(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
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

// All 256 consumer threads: quarter qq (ids q0 .. q1 - 1) of the compact select of one row; its
// ids land in ids_g directly (the four quarters' slots are disjoint), qq = 0 stores the length.
__device__ __forceinline__ void
topk_select_quarter(const uint32_t *__restrict__ keys_t, const uint32_t *__restrict__ ghist,
                    const uint32_t *__restrict__ fine_t, int count, int fb, int fe,
                    uint8_t *scratch, uint32_t bar, uint32_t parity, int q0, int q1, int qq,
                    int *ids_g, int *len_g, int tid, int lane, int warp) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  int *ids_s = reinterpret_cast<int *>(scratch + kIdsOff);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const int qn = q1 - q0;
  if (tid == 0)
    topk_stage_compact(keys_t, fine_t, count, needed, scratch, misc, bar);
  __syncwarp();
  topk_pass12_compact(ghist, row, count, fp, needed, scratch, hist, whist, misc, bar, parity, tid,
                      lane, warp);
  if (needed > 0)
    topk_refine(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  const int items = (qn + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, qn - i0));
  uint32_t sure_mask = 0u, eq_mask = 0u;
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int gi = q0 + i0 + j;
    const bool forced = forced_id(gi, fp);
    bool sure = !fp.select_forced && forced;
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(row[gi], thr, shift, sure, eq);
    const uint32_t bit = 1u << j;
    if (sure)
      sure_mask |= bit;
    if (eq)
      eq_mask |= bit;
  }
  uint32_t bs = 0u, be = 0u;
  const bool use_upper = (count - q1) < q0;
  const int s0 = use_upper ? q1 : 0, s1 = use_upper ? count : q0;
  const int nvec = (s1 - s0) >> 2;
#pragma unroll 1
  for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
    const uint4 key = reinterpret_cast<const uint4 *>(row + s0)[vi];
    const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int gi = s0 + 4 * vi + k;
      bool sure = !fp.select_forced && forced_id(gi, fp);
      bool eq = false;
      if (radix_member(gi, fp) && needed > 0)
        topk_classify(value[k], thr, shift, sure, eq);
      bs += sure ? 1u : 0u;
      be += eq ? 1u : 0u;
    }
  }
#pragma unroll 1
  for (int gi = s0 + (nvec << 2) + tid; gi < s1; gi += kConsumerThreads) {
    bool sure = !fp.select_forced && forced_id(gi, fp);
    bool eq = false;
    if (radix_member(gi, fp) && needed > 0)
      topk_classify(row[gi], thr, shift, sure, eq);
    bs += sure ? 1u : 0u;
    be += eq ? 1u : 0u;
  }
  bs = __reduce_add_sync(kFull, bs);
  be = __reduce_add_sync(kFull, be);
  if (lane == 0 && (bs | be) != 0u) {
    atomicAdd(reinterpret_cast<unsigned int *>(misc + 26), bs);
    atomicAdd(reinterpret_cast<unsigned int *>(misc + 27), be);
  }
  const uint32_t packed = (uint32_t(__popc(sure_mask)) << 16) | uint32_t(__popc(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int base_s, base_e;
  const int sure_q = int(total >> 16), eq_q = int(total & 0xffffu);
  if ((count - q1) < q0) {
    base_s = (fp.select_forced ? 0 : fp.forced) + (needed > 0 ? needed - misc[2] : 0) - sure_q -
             misc[26];
    base_e = (needed > 0 ? misc[3] : 0) - eq_q - misc[27];
  } else {
    base_s = misc[26];
    base_e = misc[27];
  }
  int sb = base_s + int(pre >> 16), eb = base_e + int(pre & 0xffffu);
#pragma unroll 1
  for (uint32_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffs(m) - 1;
    const bool sure = (sure_mask >> j) & 1u;
    int slot = -1;
    if (sure)
      slot = sb + (take_all_equal ? eb : imin(eb, equal_needed));
    else if (take_all_equal || eb < equal_needed)
      slot = sb + eb;
    if (slot >= 0 && slot < kTopK) {
      ids_g[slot] = q0 + i0 + j;
      ids_s[slot] = q0 + i0 + j;
    }
    sb += sure ? 1 : 0;
    eb += sure ? 0 : 1;
  }
  consumer_sync();
  if (qq == 0 && tid == 0)
    *len_g = kTopK;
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
  const uint32_t *keys;       // the private arena's key region (u32, request prefixes)
  uint32_t *coarse;           // [kNCap][256] coarse histogram rows
  uint32_t *fine;             // [kNCap][2048] compact fine histogram rows
  uint32_t *group_max;        // [kNCap][sum_stride] group-maximum rows
  int64_t sum_stride;         // u32 words per group-maximum row (the plan's)
  int32_t *ids;               // [kNCap][128] the selected blocks of every token
  int32_t *lengths;           // [kNCap]
  uint32_t *ticket_tok;       // [kNCap] quarter arrivals, reset by the fourth
  uint32_t *ready;            // [kReadyEntries] queue entries (unit + 1; 0: empty)
  uint32_t *head;             // queue head (claim word of the call)
  uint32_t *tail;             // queue tail (claim word of the call)
  uint8_t *sel[m3ia::kWorld]; // rank p's main IA arena + kSelRec (p = 1 .. 7)
  const uint32_t *acks;       // rank0's control page + kAck: word p = the ACK of rank p
  uint32_t pub;               // the call's publication epoch (the records' tag)
  int force_begin, force_end;
};

__device__ __forceinline__ int lpt_position(const BatchShape &s, int b) {
  int i = 0;
  while (s.lpt[i] != b)
    ++i;
  return i;
}

// One thread: the TOPK units of request b into the ready queue (after its SCORE completion, or at
// the call's entry when it has no SCORE).
__device__ __forceinline__ void topk_enqueue_request(const TopkArgs &a, const BatchShape &s,
                                                     int b) {
  const int i = lpt_position(s, b);
  const int u0 = s.topk_prefix[i], n = s.topk_prefix[i + 1] - u0;
  if (n == 0)
    return;
  const uint32_t base = atomicAdd(a.tail, uint32_t(n));
#pragma unroll 1
  for (int k = 0; k < n; ++k)
    st_release_gpu(a.ready + base + k, uint32_t(u0 + k + 1));
}

// One thread per CTA, entry of the call: the requests without SCORE (every token trivial) are
// ready at once; CTA c takes requests c, c + kGrid, ...
__device__ __forceinline__ void topk_enqueue_unscored(const TopkArgs &a, const BatchShape &s,
                                                      int cta) {
#pragma unroll 1
  for (int b = cta; b < s.n_requests; b += kGrid)
    if (!request_scored(s.past[b]))
      topk_enqueue_request(a, s, b);
}

// All 256 consumer threads, one claim step of the ready queue (tickets): a CTA without a pending
// ticket takes one when the queue holds an entry it has not claimed (head < tail: one atomicAdd
// on head, no retry); a ticket whose entry is not stored yet stays pending (`pending`, kept by
// thread 0) and the caller does other work in the meantime. The enqueuers reserve with
// atomicAdd on tail and then store their entries, so every ticket below the call's unit count is
// filled. Returns the unit of a filled ticket (its entry cleared), kTopkNoneReady when there is
// none now, kTopkAllClaimed once every unit is claimed and no ticket is pending; *has_pending (all
// threads): a ticket is pending (the CTA may not leave).
constexpr int kTopkNoneReady = -1, kTopkAllClaimed = -2;
__device__ __forceinline__ int topk_claim(const TopkArgs &a, const BatchShape &s, int &pending,
                                          bool &has_pending, int tid) {
  __shared__ int s_unit, s_pending;
  if (tid == 0) {
    const uint32_t total = uint32_t(s.topk_units);
    int r = kTopkNoneReady;
    if (pending < 0) {
      const uint32_t h = ld_relaxed_gpu(a.head);
      if (h >= total) {
        r = kTopkAllClaimed;
      } else if (h < ld_relaxed_gpu(a.tail)) {
        const uint32_t t = atomicAdd(a.head, 1u);
        if (t < total)
          pending = int(t);
        else
          r = kTopkAllClaimed;
      }
    }
    if (pending >= 0) {
      const uint32_t e = ld_acquire_gpu(a.ready + pending);
      if (e != 0u) {
        st_relaxed_gpu(a.ready + pending, 0u);
        r = int(e - 1u);
        pending = -1;
      }
    }
    s_unit = r;
    s_pending = pending >= 0;
  }
  consumer_sync();
  const int u = s_unit;
  has_pending = s_pending != 0;
  consumer_sync();
  return u;
}

// All 256 consumer threads: the token's selection records (ids: ascending ids, count of them) to
// the seven attention ranks.
__device__ __forceinline__ void topk_publish(const TopkArgs &a, const int *ids, int count,
                                             int blocks, int tok, uint8_t *scratch, int tid) {
  auto *keys = reinterpret_cast<uint32_t *>(scratch + kPublishOff);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  static_assert(kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kIdsOff, "publication scratch");
  const int id = tid < count ? ids[tid] : -1;
  // the slot's previous selection has been read by every attention rank
  if (tid < m3ia::kWorld - 1) {
    uint32_t previous;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(previous)
                   : "l"(a.acks + tid + 1)
                   : "memory");
    } while (!m3ia::publish_allowed(previous, a.pub));
  }
  if (tid < kTopK)
    keys[tid] =
        id >= 0 ? (uint32_t(m3ia::arena::sel_owner(id)) << 24) | uint32_t(m3ia::arena::sel_slot(id))
                : 0xffffffffu;
  if (tid < m3ia::kWorld)
    counts[tid] = 0;
  if (tid < 132)
    slots[tid] = 0;
  consumer_sync();
  // stable rank sort of the (owner, slot) keys (as publish_selection of the single-request stack)
  if (tid < count) {
    const uint32_t key = keys[tid];
    const uint4 *k4 = reinterpret_cast<const uint4 *>(keys);
    int rank = 0;
#pragma unroll 8
    for (int j4 = 0; j4 < kTopK / 4; ++j4) {
      const uint4 v = k4[j4];
      const int j = 4 * j4;
      rank += int(v.x < key || (v.x == key && j < tid));
      rank += int(v.y < key || (v.y == key && j + 1 < tid));
      rank += int(v.z < key || (v.z == key && j + 2 < tid));
      rank += int(v.w < key || (v.w == key && j + 3 < tid));
    }
    if (key != 0xffffffffu) {
      atomicAdd(counts + (key >> 24), 1u);
      slots[rank] = uint16_t(key & 0x00ffffffu);
    }
  }
  consumer_sync();
  if (tid < m3ia::arena::kSelRecPerTok) {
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
#pragma unroll 1
    for (int peer = 1; peer < m3ia::kWorld; ++peer)
      st_rec(a.sel[peer] + (size_t(tok) * m3ia::arena::kSelRecPerTok + tid) * 16, w0, w1, w2,
             a.pub);
  }
  consumer_sync();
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
__device__ __forceinline__ void topk_unit_run(const TopkArgs &a, const BatchShape &s, int u,
                                              uint8_t *scratch, uint32_t bar, uint32_t &parity,
                                              int tid) {
  __shared__ int s_last;
  const int lane = tid & 31, warp = tid >> 5;
  const TopkUnit tu = topk_unit_decode(s, u);
  const int b = tu.request, tok = tu.token, t = tok - kTokensPerRequest * b, past = s.past[b];
  const int C = token_blocks(past, t);
  int *ids_g = a.ids + size_t(tok) * kTopK;
  int *len_g = a.lengths + tok;
  const uint32_t *keys_t =
      a.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
  const uint32_t *ghist = a.coarse + size_t(tok) * kCoarseBins;
  const uint32_t *fine_t = a.fine + size_t(tok) * kFineCompactBins;
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff); // the token's ids for the records
  bool last = true;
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
                lane, warp);
    parity ^= 1u;
  } else {
    const int qcount = ((C + 8 * kTopkSplit - 1) / (8 * kTopkSplit)) * 8;
    const int q0 = tu.split * qcount, q1 = imin(C, q0 + qcount);
    topk_select_quarter(keys_t, ghist, fine_t, C, a.force_begin, a.force_end, scratch, bar, parity,
                        q0, q1, tu.split, ids_g, len_g, tid, lane, warp);
    parity ^= 1u;
    // the quarter's ids are stored: the token ticket (one thread, after the barrier)
    if (tid == 0) {
      const uint32_t old = atom_add_release_gpu(a.ticket_tok + tok, 1u);
      const bool fourth = old + 1u == uint32_t(kTopkSplit);
      if (fourth) {
        fence_acquire_gpu();
        st_relaxed_gpu(a.ticket_tok + tok, 0u);
      }
      s_last = fourth;
    }
    consumer_sync();
    last = s_last != 0;
    // the fourth arrival: the other quarters' ids (L2) complete the row in shared memory
    if (last && tid < kTopK)
      ids[tid] = __ldcg(ids_g + tid);
    consumer_sync();
  }
  if (tu.path == kPathStreaming || tu.path == kPathCompact) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid];
    if (tid == 0)
      *len_g = kTopK;
  }
  if (!last)
    return;
  topk_publish(a, ids, m3batch::selection_count(past, t), C, tok, scratch, tid);
  topk_clear_rows(a, past, t, tok, tid);
}

// One thread per CTA, before the first unit: the CTA's TOPK mbarrier (parity 0 next).
__device__ __forceinline__ void topk_cta_init(uint64_t *bar) {
  mbar_init(smem_u32(bar), 1);
  mbar_fence_init();
}

} // namespace topk
} // namespace m3idxb
