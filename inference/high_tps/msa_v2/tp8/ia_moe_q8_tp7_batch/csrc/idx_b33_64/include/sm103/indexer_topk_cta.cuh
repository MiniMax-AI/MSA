#pragma once
// TOPK at CTA width (all eight consumer warps on one unit, one unit in flight per CTA), namespace
// m3idxb::topkc: the TOPK code for one unit on eight warps (the group code runs four per unit),
// used by the calls whose TOPK units do not exceed one per worker (BatchShape::topk_group = 0,
// indexer_batch_shape.cuh); the TOPK groups' code (two units in flight per CTA) is
// indexer_batch_topk.cuh. The selection arithmetic, the record format and the id order are the
// same in both (bitwise ids / records); the ready queue, its entries and the claim protocol are
// shared (TopkArgs / TopkPre are indexer_batch_topk.cuh's). Two widths because the call's TOPK
// tail decides its end: with more than one CTA-width unit per worker the queue drains sooner with
// two units in flight per CTA, otherwise one unit on all eight warps ends each row sooner
// (policy::topk_group_mode).
#include "indexer_batch_topk.cuh"

#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_sync.cuh"

namespace m3idxb {
namespace topkc {

using namespace m3idx; // the indexer primitives (barriers, bulk copies, loads, stores)
static_assert(m3ia::kWorld == 8, "eight ranks: rank0 and seven attention ranks");

constexpr unsigned kFull = 0xffffffffu;
// Exclusive prefix over the lanes of c (0 .. 7: a lane's listed entries of one quad) by three
// ballots; *total: the warp's sum (the sums a five-step shuffle scan gives, in fewer dependent
// steps).
__device__ __forceinline__ int quad_excl_scan(int c, int lane, int &total) {
  const uint32_t lt = (1u << lane) - 1u;
  int pre = 0, tot = 0;
#pragma unroll
  for (int bit = 0; bit < 3; ++bit) {
    const uint32_t m = __ballot_sync(kFull, (c >> bit) & 1);
    pre += __popc(m & lt) << bit;
    tot += __popc(m) << bit;
  }
  total = tot;
  return pre;
}
constexpr int kMaxBlocks = 16384; // keys staged in shared memory (compact and quarter rows)
constexpr uint32_t kKeysOff = 0;
constexpr uint32_t kHistOff = kKeysOff + kMaxBlocks * 4;
constexpr uint32_t kWHistOff = kHistOff + 256 * 4;
constexpr uint32_t kIdsOff = kWHistOff + kConsumerWarps * 256 * 4;
constexpr uint32_t kMiscOff = kIdsOff + kTopK * 4;
constexpr uint32_t kScratchEnd = kMiscOff + 128;
constexpr uint32_t kFineCompactMask = uint32_t(kFineCompactBins - 1);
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
// this thread's generic shared memory accesses before later async-proxy writes (the compact rows'
// bulk copies) into the same bytes
__device__ __forceinline__ void fence_proxy_async_shared() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ---- select helpers (as in the single-request stack,
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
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
  // every lane walks its own eight counts branch-free (r is warp-uniform); lane wl's walk is the
  // walk over the counts it would broadcast, so its digit and rank (taken by two shuffles) are the
  // same as the broadcast walk's, with two shuffles instead of eight
  int digit = -1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const bool open = digit < 0;
    const bool hit = open && r <= c[j];
    digit = hit ? 255 - 8 * wl - j : digit;
    r = (open && !hit) ? r - c[j] : r;
  }
  out_digit = __shfl_sync(kFull, digit, wl);
  out_rank = __shfl_sync(kFull, r, wl);
}

template <int kStride = 1>
__device__ __forceinline__ void digit_select_warp_coal(const uint32_t *__restrict__ g, int rank,
                                                       int &out_digit, int &out_rank, int &out_pop,
                                                       int lane) {
  int v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = int(__ldcg(g + (32 * j + lane) * kStride));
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

// kGlb: `row` is a key row of the private arena (written by other CTAs of this call, published
// by the unit's ready-queue acquire): L2-coherent loads (ld.global.cg); otherwise shared memory.
template <bool kGlb = false>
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
    // four independent vector loads in flight per thread (the counts do not depend on the order)
#pragma unroll 1
    for (int vb = tid; vb < nvec; vb += 4 * kConsumerThreads) {
      uint4 kv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int vi = vb + q * kConsumerThreads;
        kv[q] = vi < nvec ? (kGlb ? __ldcg(reinterpret_cast<const uint4 *>(row) + vi)
                                  : reinterpret_cast<const uint4 *>(row)[vi])
                          : zero;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int vi = vb + q * kConsumerThreads;
        if (vi < nvec) {
          const uint32_t value[4] = {kv[q].x, kv[q].y, kv[q].z, kv[q].w};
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
      }
    }
    for (int i = (nvec << 2) + tid; i < n; i += kConsumerThreads) {
      if (radix_member(i, fp)) {
        const uint32_t k = kGlb ? __ldcg(row + i) : row[i];
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      if (i < n && radix_member(i, fp)) {
        const uint32_t k = kGlb ? __ldcg(row + i) : row[i];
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

template <bool kGlb = false>
__device__ __forceinline__ void topk_refine(const uint32_t *row, int n, const ForcePlan &fp,
                                            int *hist, int *whist, int *misc, int tid, int lane,
                                            int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    topk_digit_hist<kGlb>(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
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
constexpr int kSumLoads = 1;
// The token's group-maximum row staged in shared memory for the listing from the group maxima
// (topk_stream_groupmax): every consumer thread loads its quads of the row at once (one round trip)
// into the stream-list region, which nothing else uses before the hit groups are listed (the list
// entries are written after the CTA barrier that follows the hit listing); the listing's passes
// (largest pure maximum and pure count, prefix-distance histogram, hit groups) read it there. A row
// beyond the region (contexts above the plan geometry's 2^20) takes the full-row passes.
constexpr uint32_t kStreamSumOff = 0; // the stream-list region's start (static_assert below)
// group-maximum quads of the longest row of a 2^20 context (past 2^20, row 7: 65,537 blocks)
constexpr int kSumQuads20 =
    ((m3batch::row_blocks(1 << 20, kTokensPerRequest - 1) + kIdxSumBlocks - 1) / kIdxSumBlocks +
     3) /
    4;
constexpr int kStageLoads = (kSumQuads20 + kConsumerThreads - 1) / kConsumerThreads;
constexpr int kGroupLoads = 1;
constexpr int kStreamCapW = 768;
constexpr int kGroupCapW = 448;
constexpr uint32_t kStreamListOff = 0;
constexpr uint32_t kStreamCntOff = kStreamListOff + uint32_t(kConsumerWarps) * kStreamCapW * 8u;
constexpr uint32_t kStreamGroupOff = kStreamCntOff + 64u * 4u;
constexpr uint32_t kStreamSelBit = 0x80000000u;
static_assert(kSumQuads20 == 1025 && kStreamSumOff == kStreamListOff &&
                  kStreamSumOff + uint32_t(kSumQuads20) * 16u <= kStreamCntOff &&
                  kStreamSumOff % 16u == 0u,
              "the group-maximum row of a 2^20 context fits the stream-list region");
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
  // every warp takes an equal share (a 128K row's 129 words: 17 per warp instead of 32 on five
  // warps): the listing and its key loads split over all eight warps; ranges stay contiguous and
  // in warp order, so the lists keep id order
  const int segq = (nq + kConsumerWarps - 1) / kConsumerWarps;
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
                                                 int &n, int &ns_lane, int &nc_lane, uint32_t &kmax,
                                                 int lane) {
  const uint32_t key[4] = {kv.x, kv.y, kv.z, kv.w};
  uint32_t ms = 0u, mc = 0u;
  // branch-free (predicated): the conditions of the classification and of the list stores are
  // selects, so no divergent branch (and no convergence barrier) sits in the pass
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    const bool in = i < iend;
    const bool rm = radix_member(i, fp);
    const bool cand = in && rm && (key[j] >> 16) >= lo16;
    const bool sure = in && !rm && !fp.select_forced;
    mc |= (cand ? 1u : 0u) << j;
    ms |= (sure ? 1u : 0u) << j;
    kmax = cand ? max(kmax, key[j]) : kmax;
  }
  const uint32_t fm = ms | mc;
  int tot;
  int pos = n + quad_excl_scan(__popc(fm), lane, tot);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const bool f = ((fm >> j) & 1u) != 0u;
    if (f && pos < kStreamCapW)
      list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
    pos += f ? 1 : 0;
  }
  n += tot;
  // the lane's own counts; the caller sums them over the warp once, after the listing
  ns_lane += int(__popc(ms));
  nc_lane += int(__popc(mc));
}

// The dry streaming select (a pilot's warm-up, topk_select_streaming with dry): a synthetic row
// instead of the global key and group-maximum rows, computed in registers (no global load): key i
// = (i + 1) << 11 (increasing, distinct, below 2^32 for every row of the plan's 2^20 context), the
// group maximum of group g its last key; the select's common path runs on it to its end.
__device__ __forceinline__ uint32_t dry_key(int i, int count) {
  return i < count ? uint32_t(i + 1) << 11 : 0u;
}
__device__ __forceinline__ uint4 dry_key_quad(int v, int count) {
  return make_uint4(dry_key(4 * v, count), dry_key(4 * v + 1, count), dry_key(4 * v + 2, count),
                    dry_key(4 * v + 3, count));
}
__device__ __forceinline__ uint32_t dry_group_max(int g, int count) {
  const int e = g * kIdxSumBlocks;
  return e < count ? dry_key(min(e + kIdxSumBlocks, count) - 1, count) : 0u;
}
__device__ __forceinline__ uint4 dry_sum_quad(int q, int count) {
  return make_uint4(dry_group_max(4 * q, count), dry_group_max(4 * q + 1, count),
                    dry_group_max(4 * q + 2, count), dry_group_max(4 * q + 3, count));
}
static_assert((uint64_t((1 << 20) + kIdxSumBlocks) << 11) < (uint64_t(1) << 32),
              "the dry row's keys stay below 2^32 for every row of a 2^20 context");

// Listing from the group maxima (sv holds the warp's first batch): false (CTA-uniform) when a
// warp's group list overflows.
__device__ __forceinline__ bool stream_list_cand_by_sum(const uint32_t *__restrict__ row, int count,
                                                        const ForcePlan &fp, uint32_t lo16,
                                                        uint8_t *scratch, const StreamSumSeg &gs,
                                                        int &n, int &ns, int &nc, uint32_t &kmax,
                                                        int lane, int warp, bool dry) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *glist = reinterpret_cast<int *>(scratch + kStreamGroupOff) + warp * kGroupCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lo = lo16 << 16;
  // the row's group-maximum quads, staged by topk_select_streaming
  const uint32_t ms = smem_u32(scratch + kStreamSumOff);
  int nh = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32) {
    {
      const int q = qb + lane;
      const int g0 = 4 * q;
      const uint4 mv =
          q < gs.q1 ? m3idx::lds_128(ms + 16u * uint32_t(q)) : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t m[4] = {mv.x, mv.y, mv.z, mv.w};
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
      int tot;
      int pos = nh + quad_excl_scan(__popc(hm), lane, tot);
      // predicated stores (no divergent branch in the pass)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const bool f = ((hm >> j) & 1u) != 0u;
        if (f && pos < kGroupCapW)
          glist[pos] = g0 + j;
        pos += f ? 1 : 0;
      }
      nh += tot;
    }
  }
  if (lane == 0)
    cnt[5 * kConsumerWarps + warp] = nh;
  consumer_sync();
  bool over = false;
  // the CTA's hit groups in warp order (= group order: the warps' segments are contiguous and in
  // warp order) split into equal contiguous shares, one per warp, so that every warp loads and
  // lists about the same number of candidate groups; warp w's share precedes warp w + 1's, so the
  // lists keep id order across the warps (the same hit groups, the same entries in the same order
  // over the concatenated lists)
  int hpre[kConsumerWarps + 1];
  hpre[0] = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const int c = cnt[5 * kConsumerWarps + w];
    over = over || c > kGroupCapW;
    hpre[w + 1] = hpre[w] + c;
  }
  if (over)
    return false;
  const int htot = hpre[kConsumerWarps];
  const int hshare = (htot + kConsumerWarps - 1) / kConsumerWarps;
  const int hb = min(warp * hshare, htot), he = min(hb + hshare, htot);
  const int *glist0 = reinterpret_cast<const int *>(scratch + kStreamGroupOff);
  const uint4 *row4 = reinterpret_cast<const uint4 *>(row);
  constexpr int kQuads = kIdxSumBlocks / 4;
  constexpr int kGroupsPerPass = 32 / kQuads;
  static_assert(kGroupLoads == 1, "one key quad per lane and pass");
  // the lane's key quad of pass it (hit it + lane / kQuads of the warp's share, read from the
  // listing warp's group list); the quad of the next pass is loaded before this pass's quad is
  // classified (two passes in flight, rotating in registers; same quads, same order: at CTA width a
  // long row's eight warps list many passes each, and two passes in flight hide the loads without
  // the register cost of more)
  const auto cand_load = [&](int it, uint4 &kv, int &ia) {
    const int gi = it + lane / kQuads;
    kv = make_uint4(0u, 0u, 0u, 0u);
    ia = count;
    if (gi < he) {
      // the listing warp sw of hit gi (the last w with hpre[w] <= gi: hpre is non-decreasing) and
      // its list's offset, by constant indices only (no dynamically indexed local array)
      int off = 0;
#pragma unroll
      for (int w = 1; w < kConsumerWarps; ++w)
        off = gi >= hpre[w] ? w * kGroupCapW - hpre[w] : off;
      const int i0 = glist0[gi + off] * kIdxSumBlocks + 4 * (lane % kQuads);
      if (i0 < count) {
        ia = i0;
        kv = dry ? dry_key_quad(i0 >> 2, count) : __ldcg(row4 + (i0 >> 2));
      }
    }
  };
  uint4 kv;
  int ia;
  int ns_l = 0, nc_l = 0; // the lane's sure / candidate counts (summed over the warp below)
  cand_load(hb, kv, ia);
#pragma unroll 1
  for (int it = hb; it < he; it += kGroupsPerPass) {
    uint4 kvn;
    int ian;
    cand_load(it + kGroupsPerPass, kvn, ian);
    stream_cand_quad(kv, ia, count, fp, lo16, list, n, ns_l, nc_l, kmax, lane);
    kv = kvn;
    ia = ian;
  }
  ns += int(__reduce_add_sync(kFull, uint32_t(ns_l)));
  nc += int(__reduce_add_sync(kFull, uint32_t(nc_l)));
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
__device__ __forceinline__ bool topk_stream_groupmax(const uint32_t *__restrict__ row, int count,
                                                     const ForcePlan &fp, int needed,
                                                     uint8_t *scratch, int *hist, int *whist,
                                                     int *misc, int *ids, const StreamSumSeg &gs,
                                                     int tid, int lane, int warp, bool dry) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  // the row's group-maximum quads, staged by topk_select_streaming behind its CTA barrier
  const uint32_t ms = smem_u32(scratch + kStreamSumOff);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  int *wh = whist + warp * 256;

  // The largest pure-group maximum and the number of pure groups.
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  uint32_t gmax = 0u;
  int npure = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32) {
    {
      const int q = qb + lane;
      const uint4 v = q < gs.q1 ? m3idx::lds_128(ms + 16u * uint32_t(q)) : zero;
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        const bool pure = q < gs.q1 && e >= fp.nb && e + kIdxSumBlocks <= fp.ne;
        gmax = pure ? max(gmax, m[j]) : gmax;
        npure += pure ? 1 : 0;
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
  for (int qb = gs.q0; qb < gs.q1; qb += 32) {
    {
      const int q = qb + lane;
      const uint4 v = q < gs.q1 ? m3idx::lds_128(ms + 16u * uint32_t(q)) : zero;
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
  if (!stream_list_cand_by_sum(row, count, fp, lo16, scratch, gs, n, ns, nc, kmax, lane, warp, dry))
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
    misc[7] = 0;
  }
  consumer_sync();
  // A threshold bucket of at most 32 keys still to split (rank < population): one warp finds the
  // needed key T itself -- the rank-th largest of the bucket's keys (gathered from the eight warps'
  // lists into the free warp-histogram words) -- instead of the 8-bit digit passes below, and sets
  // the select words the passes would end with (thr = T, shift 0, the rank among the keys equal to
  // T, their count): the same sure / equal classes, so the same ids. If the gathered count differs
  // from the bucket's population (never: both count the listed non-forced keys with T's 16-bit
  // prefix), the words keep the 16-bit level and the passes run.
  if (misc[2] < misc[3] && misc[3] <= 32) {
    const uint32_t p16 = uint32_t(misc[0]);
    uint32_t *bk = reinterpret_cast<uint32_t *>(whist);
#pragma unroll 1
    for (int p = lane; p < n_w; p += 32) {
      const uint2 en = list[p];
      if (!(en.x & kStreamSelBit) && (en.y >> 16) == p16) {
        const int slot = atomicAdd(misc + 7, 1);
        if (slot < 32)
          bk[slot] = en.y;
      }
    }
    consumer_sync();
    if (warp == 0) {
      const int m = min(misc[7], 32), r = misc[2];
      const uint32_t k = lane < m ? bk[lane] : 0u;
      int gt = 0, ge = 0;
#pragma unroll 1
      for (int jj = 0; jj < m; ++jj) {
        const uint32_t o = __shfl_sync(kFull, k, jj);
        gt += o > k ? 1 : 0;
        ge += o >= k ? 1 : 0;
      }
      const uint32_t bt = __ballot_sync(kFull, lane < m && gt < r && r <= ge);
      const int tl = bt != 0u ? __ffs(bt) - 1 : 0;
      const uint32_t tk = __shfl_sync(kFull, k, tl);
      const int ngt = __shfl_sync(kFull, gt, tl), nge = __shfl_sync(kFull, ge, tl);
      if (lane == 0 && bt != 0u && misc[7] == misc[3]) {
        misc[0] = int(tk);
        misc[1] = 0;
        misc[2] = r - ngt;
        misc[3] = nge - ngt;
      }
    }
    consumer_sync();
  }
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3] || misc[1] == 0)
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
  // one pass over the warp's list counts its equal entries (key prefix == thr) and its sure ones
  // (forced, or key prefix > thr); a warp's selected count is then its sure entries plus its equal
  // entries whose CTA-wide equal rank (eq0 + the rank inside the warp) is below equal_needed (all
  // of them when take_all_equal) -- the count stream_entry_selected's pass gives, without the pass
  int neq = 0, nsure = 0;
#pragma unroll 1
  for (int p0 = 0; p0 < n_w; p0 += 32) {
    const int p = p0 + lane;
    bool eq = false, sure = false;
    if (p < n_w) {
      const uint2 en = list[p];
      const uint32_t kp = en.y >> shift;
      sure = (en.x & kStreamSelBit) != 0u || kp > thr;
      eq = !(en.x & kStreamSelBit) && kp == thr;
    }
    neq += __popc(__ballot_sync(kFull, eq));
    nsure += __popc(__ballot_sync(kFull, sure));
  }
  if (lane == 0) {
    cnt[3 * kConsumerWarps + warp] = neq;
    cnt[4 * kConsumerWarps + warp] = nsure;
  }
  consumer_sync();
  int eq0 = 0, slot0 = 0, total_sel = 0;
  {
    int eqw = 0; // the equal entries of the warps before w
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const int e = cnt[3 * kConsumerWarps + w];
      const int c =
          cnt[4 * kConsumerWarps + w] + (take_all_equal ? e : max(0, min(e, equal_needed - eqw)));
      eq0 = w == warp ? eqw : eq0;
      slot0 += w < warp ? c : 0;
      total_sel += c;
      eqw += e;
    }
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
  // every reader of the staged keys and fine row waits for the bulk copies' own barrier (one phase
  // per staging, the caller's parity; the next staging on it follows this unit's barriers); the
  // barrier below publishes warp 0's select words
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
  // the copies overwrite bytes the consumer threads accessed generically before (the earlier
  // units' stream lists, sums, select words and publication slots, the pilot's dry run): every
  // thread's proxy fence, then the barrier, precede thread 0's copies (earlier phases: body)
  fence_proxy_async_shared();
  consumer_sync();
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
// The compact select out of line (one call per compact unit), so that a streaming unit's
// publication follows its select call in the cold instruction stream of topk_unit_run (the code
// layout of the CUDA 13.4 toolchain; a rename or compiler change needs a performance re-check).
__device__ __noinline__ void topk_select_compact(const uint32_t *__restrict__ keys_t,
                                                 const uint32_t *__restrict__ ghist,
                                                 const uint32_t *__restrict__ fine_t, int count,
                                                 int fb, int fe, uint8_t *scratch, uint32_t bar,
                                                 uint32_t parity, int tid, int lane, int warp) {
  topk_select(keys_t, ghist, fine_t, count, fb, fe, scratch, bar, parity, tid, lane, warp);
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
  // (the proxy fence and barrier of topk_select)
  fence_proxy_async_shared();
  consumer_sync();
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

// All 256 consumer threads: zero group-maximum row g of n words (16-B stores when g is 16-B
// aligned, the words of every group of the row).
__device__ __forceinline__ void topk_zero_group_row(uint32_t *g, int n, int tid) {
  int i0 = 0;
  if ((reinterpret_cast<uintptr_t>(g) & 15u) == 0u) {
    const int n4 = n >> 2;
    uint4 *g4 = reinterpret_cast<uint4 *>(g);
#pragma unroll 1
    for (int i = tid; i < n4; i += kConsumerThreads)
      g4[i] = make_uint4(0u, 0u, 0u, 0u);
    i0 = 4 * n4;
  }
#pragma unroll 1
  for (int i = i0 + tid; i < n; i += kConsumerThreads)
    g[i] = 0u;
}
// All 256 consumer threads: the long-history select of one row (keys and group maxima in global
// memory); the ids land at scratch + kIdsOff.
__device__ __noinline__ bool topk_select_streaming(const uint32_t *__restrict__ scores_t,
                                                   const uint32_t *__restrict__ sum_t, int count,
                                                   int fb, int fe, uint8_t *scratch, int tid,
                                                   int lane, int warp, bool dry,
                                                   uint32_t *gzero = nullptr, int gzero_n = 0) {
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const StreamSumSeg gs = stream_sum_seg(count, warp);
  uint4 sv[kSumLoads];
  if (dry) {
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = make_uint4(0u, 0u, 0u, 0u);
  } else {
    stream_sum_prefetch(sum_t, gs, lane, sv);
  }
  // the listing from the group maxima: the row's quads into shared memory (CTA-uniform)
  const int nq = (gs.ng + 3) >> 2;
  const bool staged =
      needed > 0 && !fp.select_forced && uint32_t(nq) * 16u <= kStreamCntOff - kStreamSumOff;
  if (staged) {
    const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum_t);
    const uint32_t ms = smem_u32(scratch + kStreamSumOff);
    uint4 t[kStageLoads];
#pragma unroll
    for (int k = 0; k < kStageLoads; ++k) {
      const int i = tid + k * kConsumerThreads;
      t[k] =
          i < nq ? (dry ? dry_sum_quad(i, count) : __ldcg(sum4 + i)) : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int k = 0; k < kStageLoads; ++k) {
      const int i = tid + k * kConsumerThreads;
      if (i < nq)
        m3idx::sts_128(ms + 16u * uint32_t(i), t[k]);
    }
  }
  if (tid == 0) {
    misc[0] = 0;
    misc[1] = 16;
    misc[2] = needed;
    misc[3] = 0;
  }
  consumer_sync();
  // staged: every later step reads the shared copy of the group-maximum row (or, after a list
  // overflow, the keys), never sum_t again, and SCORE's red.max writes to the row precede the
  // request's completion acquire: the caller's row (gzero: the token's row, gzero_n words) is
  // zeroed here, its stores overlapping the selection, instead of after the publication
  const bool gz = staged && !dry && gzero != nullptr;
  if (gz)
    topk_zero_group_row(gzero, gzero_n, tid);
  // the group-maximum select (the common path) first in the code, the all-forced fast path after
  // it (the two conditions exclude each other: staged needs needed > 0)
  if (staged) {
    // (a dry pass ends here either way: it does not take the full-row passes, whose loads read
    // rows)
    if (topk_stream_groupmax(scores_t, count, fp, needed, scratch, hist, whist, misc, ids, gs, tid,
                             lane, warp, dry) ||
        dry)
      return gz;
  } else if (dry) {
    return false;
  } else if (needed == 0) {
    if (topk_stream_fast<true>(scores_t, sum_t, count, fp, needed, scratch, hist, whist, misc, ids,
                               gs, sv, tid, lane, warp))
      return false;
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
    topk_digit_hist<true>(scores_t, count, fp, 24, 0u, hist, whist, tid, lane, warp);
    topk_select_digit(hist, needed, 24, misc, lane, warp);
    if (misc[2] < misc[3]) {
      topk_digit_hist<true>(scores_t, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane,
                            warp);
      topk_select_digit(hist, misc[2], 16, misc, lane, warp);
    }
    topk_refine<true>(scores_t, count, fp, hist, whist, misc, tid, lane, warp);
  }
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  uint32_t local_sure = 0, local_equal = 0;
  // the thread's keys in batches of eight independent loads (same keys, same order of use)
  constexpr int kBatch = 8;
#pragma unroll 1
  for (int j0 = 0; j0 < nitem; j0 += kBatch) {
    uint32_t kb[kBatch];
#pragma unroll
    for (int q = 0; q < kBatch; ++q)
      kb[q] = j0 + q < nitem ? __ldcg(scores_t + i0 + j0 + q) : 0u;
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      if (j0 + q < nitem) {
        const int i = i0 + j0 + q;
        const bool forced = forced_id(i, fp);
        bool sure = !fp.select_forced && forced;
        bool equal = false;
        if (radix_member(i, fp) && needed > 0)
          topk_classify(kb[q], thr, shift, sure, equal);
        local_sure += sure ? 1u : 0u;
        local_equal += equal ? 1u : 0u;
      }
    }
  }
  uint32_t total_sure, total_equal;
  const uint32_t pre_sure = block_excl_sum_u32(local_sure, total_sure, wsum, lane, warp);
  const uint32_t pre_equal = block_excl_sum_u32(local_equal, total_equal, wsum, lane, warp);
  int sb = int(pre_sure), eb = int(pre_equal);
#pragma unroll 1
  for (int j0 = 0; j0 < nitem; j0 += kBatch) {
    uint32_t kb[kBatch];
#pragma unroll
    for (int q = 0; q < kBatch; ++q)
      kb[q] = j0 + q < nitem ? __ldcg(scores_t + i0 + j0 + q) : 0u;
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      if (j0 + q < nitem) {
        const int i = i0 + j0 + q;
        const bool forced = forced_id(i, fp);
        bool sure = !fp.select_forced && forced;
        bool equal = false;
        if (radix_member(i, fp) && needed > 0)
          topk_classify(kb[q], thr, shift, sure, equal);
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
    }
  }
  consumer_sync();
  return gz;
}

// ---- the multi-request layer -------------------------------------------------------------------

using TopkArgs = topk::TopkArgs; // the ready queue and claim words are shared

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
  // one release fence for the request's entries (fence + relaxed stores: the release pattern the
  // claim's acquire pairs with), instead of a release per entry
  fence_acq_rel_gpu();
#pragma unroll 1
  for (int k = 0; k < n; ++k)
    st_relaxed_gpu(a.ready + base + k, uint32_t(u0 + k + 1));
}

// One thread per CTA, entry of the call: the requests without SCORE (every token trivial) are
// ready at once; CTA c takes requests c, c + kGrid, ...
__device__ __forceinline__ void topk_enqueue_unscored(const TopkArgs &a, const BatchShape &s,
                                                      int cta) {
#pragma unroll 1
  for (int b = cta; b < s.n_requests; b += kGrid)
    if (!request_scored(s.past[b]))
      topkc::topk_enqueue_request(a, s, b);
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
// Thread 0's prefetched claim words (relaxed L2 reads issued while a SCORE unit runs, used by the
// next claim step): valid 1 = head and tail (no pending ticket), 2 = the pending ticket's entry.
// head only grows, so a stale head >= total still means every unit is claimed; a stale head < tail
// only leads to a ticket, which the pending protocol serves like a fresh one.
using TopkPre = topk::TopkPre;
__device__ __forceinline__ void topk_prefetch(const TopkArgs &a, int pending, TopkPre &pre) {
  if (pending >= 0) {
    pre.e = ld_relaxed_gpu(a.ready + pending);
    pre.valid = 2;
  } else {
    pre.h = ld_relaxed_gpu(a.head);
    pre.t = ld_relaxed_gpu(a.tail);
    pre.valid = 1;
  }
}
__device__ __forceinline__ int topk_claim(const TopkArgs &a, const BatchShape &s, int &pending,
                                          bool &has_pending, TopkPre &pre, int tid) {
  __shared__ int s_unit, s_pending;
  if (tid == 0) {
    const uint32_t total = uint32_t(s.topk_units);
    int r = kTopkNoneReady;
    bool last = false; // the unit returned holds the call's last ticket
    if (pending < 0) {
      // head and tail in one round trip (two independent relaxed loads); the tail value is only
      // compared when head < total
      if (pre.valid != 1) {
        pre.h = ld_relaxed_gpu(a.head);
        pre.t = ld_relaxed_gpu(a.tail);
      }
      const uint32_t h = pre.h;
      if (h >= total) {
        r = kTopkAllClaimed;
      } else if (h < pre.t) {
        const uint32_t t = atomicAdd(a.head, 1u);
        if (t < total)
          pending = int(t);
        else
          r = kTopkAllClaimed;
        pre.valid = 0; // a new ticket: its entry is read now
      }
    }
    if (pending >= 0) {
      uint32_t e;
      if (pre.valid == 2) {
        e = pre.e; // relaxed read of the release-stored entry: the acquire fence below orders it
        if (e != 0u)
          fence_acquire_gpu();
      } else {
        e = ld_acquire_gpu(a.ready + pending);
      }
      if (e != 0u) {
        st_relaxed_gpu(a.ready + pending, 0u);
        r = int(e - 1u);
        last = uint32_t(pending) + 1u >= total;
        pending = -1;
      }
    }
    // after the call's last ticket head >= total for good (head only grows): the next claim step
    // answers "all claimed" from these words instead of reading head and tail again
    pre.valid = last ? 1 : 0;
    if (last) {
      pre.h = total;
      pre.t = total;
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

// 1 once the CTA has seen every attention rank's ACK equal to pub - 1 in this call (set by thread 0
// behind a consumer barrier, cleared at the CTA's entry by topk_cta_init).
__shared__ int s_acks_ok;

// The ACK of attention rank i + 1 (thread i < kWorld - 1), relaxed: the value only decides
// whether the record stores may go; their ordering comes from ack_acquire. Issued at the start of
// a CTA's (group's) first TOPK unit of the call, so that its round trip overlaps the unit's key
// loads and selection instead of preceding them.
__device__ __forceinline__ uint32_t ack_load_relaxed(const uint32_t *acks, int i) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(acks + i + 1) : "memory");
  return v;
}
// Thread i < kWorld - 1 with v = a relaxed read of rank i + 1's ACK: polls (relaxed) until
// ACK == pub - 1 (the slot's previous selection has been read), then fence.acquire.sys: the relaxed
// read that observed the rank's release followed by the acquire fence orders the thread's later
// operations behind it, and the caller's barrier (warp or consumer barrier) every record store of
// the publication (an ld.acquire.sys poll split in two).
__device__ __forceinline__ void ack_acquire(const uint32_t *acks, int i, uint32_t v, uint32_t pub) {
  while (!m3ia::publish_allowed(v, pub))
    v = ack_load_relaxed(acks, i);
  asm volatile("fence.acquire.sys;" ::: "memory");
}

// All 256 consumer threads: the token's selection records (ids: ascending ids, count of them) to
// the seven attention ranks.
__device__ __forceinline__ void topk_publish(const TopkArgs &a, const int *ids, int count,
                                             int blocks, int tok, uint8_t *scratch, int tid,
                                             uint32_t ackv) {
  auto *keys = reinterpret_cast<uint32_t *>(scratch + kPublishOff);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  static_assert(kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kIdsOff, "publication scratch");
  const int id = tid < count ? ids[tid] : -1;
  // the slot's previous selection has been read by every attention rank: polled by the CTA's
  // first publication of the call (an ACK seen equal to pub - 1 stays so until the ranks have read
  // this call's records, i.e. after every publication; the acquire and the CTA barriers order the
  // CTA's later record stores behind it)
  const bool acked = s_acks_ok != 0 || topk::acks_early_seen();
  // (ackv: thread tid's relaxed read of the ACK, issued at the unit's start; ack_acquire re-polls
  // until ACK == pub - 1 and takes the acquire)
  if (!acked && tid < m3ia::kWorld - 1)
    ack_acquire(a.acks, tid, ackv, a.pub);
  // the stable (owner, slot) order of the ascending ids (owner = id % 8, slot = id / 8) is a
  // counting sort by owner: rank = the ids of smaller owners + the same owner's ids before this
  // one (per-warp ballot counts of the four id warps in wcnt[warp][owner], the keys area)
  const int lane = tid & 31, warp = tid >> 5;
  const int own = id >= 0 ? m3ia::arena::sel_owner(id) : -1;
  uint32_t *wcnt = keys;
  uint32_t pre = 0u;
  if (warp < kTopK / 32) {
    uint32_t lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
#pragma unroll
    for (int o = 0; o < m3ia::kWorld; ++o) {
      const uint32_t m = __ballot_sync(kFull, own == o);
      if (own == o)
        pre = uint32_t(__popc(m & lt));
      if (lane == 0)
        wcnt[warp * m3ia::kWorld + o] = uint32_t(__popc(m));
    }
  }
  if (tid < 132)
    slots[tid] = 0;
  consumer_sync();
  if (tid == 0)
    s_acks_ok = 1;
  if (own >= 0) {
    uint32_t rank = pre;
#pragma unroll
    for (int w = 0; w < kTopK / 32; ++w) {
#pragma unroll
      for (int o = 0; o < m3ia::kWorld; ++o)
        rank += o < own ? wcnt[w * m3ia::kWorld + o] : 0u;
      rank += w < warp ? wcnt[w * m3ia::kWorld + own] : 0u;
    }
    slots[rank] = uint16_t(m3ia::arena::sel_slot(id));
  }
  consumer_sync();
  // the 23 records to the seven attention ranks, one record store per thread
  constexpr int kRecs = m3ia::arena::kSelRecPerTok;
  if (tid < kRecs * (m3ia::kWorld - 1)) {
    const int rec = tid % kRecs, peer = 1 + tid / kRecs;
    uint32_t w0, w1, w2;
    if (rec == 0) {
      uint32_t c[m3ia::kWorld];
#pragma unroll
      for (int o = 0; o < m3ia::kWorld; ++o) {
        c[o] = 0u;
#pragma unroll
        for (int w = 0; w < kTopK / 32; ++w)
          c[o] += wcnt[w * m3ia::kWorld + o];
      }
      w0 = c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24);
      w1 = c[4] | (c[5] << 8) | (c[6] << 16) | (c[7] << 24);
      w2 = m3ia::arena::sel_head_word2(count, blocks);
    } else {
      const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (rec - 1));
      w0 = words[0];
      w1 = words[1];
      w2 = words[2];
    }
    st_rec(a.sel[peer] + (size_t(tok) * kRecs + rec) * 16, w0, w1, w2, a.pub);
  }
  consumer_sync();
}

// All 256 consumer threads: clear the rows SCORE wrote for token t of request b.
// gm_done: the unit's select has zeroed the token's group-maximum row already (the staged
// streaming select, topk_select_streaming).
__device__ __forceinline__ void topk_clear_rows(const TopkArgs &a, int past, int t, int tok,
                                                int tid, bool gm_done = false) {
  if (topk_clears_hist(past, t)) {
    a.coarse[size_t(tok) * kCoarseBins + tid] = 0u;
    uint4 *f = reinterpret_cast<uint4 *>(a.fine + size_t(tok) * kFineCompactBins);
    f[tid] = make_uint4(0u, 0u, 0u, 0u);
    f[tid + kConsumerThreads] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (topk_clears_group_max(past) && !gm_done)
    topk_zero_group_row(a.group_max + size_t(tok) * size_t(a.sum_stride),
                        int(m3batch::group_stride(past)), tid);
  static_assert(kCoarseBins == kConsumerThreads && kFineCompactBins == 8 * kConsumerThreads,
                "one coarse bin and eight fine bins per thread");
}

// ---- small requests (kPathSmall): one warp per row --------------------------------------------
// Row t of request b (warp t), C = token_blocks(past, t) <= kSmallMaxBlocks, lane l holding ids
// kKeys l .. kKeys l + kKeys - 1: kKeys = 8 for C <= 256 (every lane holds keys; the rows of 4K
// histories), else 16 (topk_small_request picks per row). C <= 128: ids 0 .. C - 1 (the trivial
// path). Otherwise topk_select's selection: fp = force_plan(C, fb, fe), needed = fp.rank; T = the
// needed-th largest key among the radix members (the largest T with #{members with key >= T} >=
// needed, bit by bit from the top); the sure ids (forced ids of an unforced selection, members with
// key > T) and the first needed - #{members with key > T} members with key == T in id order; the
// 128 ids ascending (the same set and order as the digit selections and the placement of
// topk_select). Publication as topk_publish: the (owner = id % 8, slot = id / 8) keys of the
// ascending ids sorted stably by owner (a counting sort: within an owner the ascending ids keep
// their order), rec 0 = the owner counts and sel_head_word2(count, C), recs 1 .. 22 = six u16 slots
// each, tag pub, to the seven attention ranks. SCORE counts no histogram row of a small request, so
// none is cleared.
constexpr int kSmallKeysPerLane = kSmallMaxBlocks / 32;
constexpr int kWorldRanks = m3ia::kWorld; // owners of the selection records (id % 8)
static_assert(kWorldRanks == 8, "owner = id % 8: id i0 + j has owner j % 8 (i0 a multiple of 8)");
constexpr uint32_t kSmallSlotsBytes = 272; // per warp: 132 u16 slots (16-B rounded)
static_assert(kSmallKeysPerLane == 16 && kSmallMaxBlocks <= kIdxLongMinBlocks &&
                  kPublishOff + kConsumerWarps * kSmallSlotsBytes <= kIdsOff,
              "small rows: 16 keys per lane; the per-warp slot rows in the publication scratch");

__device__ __forceinline__ uint32_t small_excl_scan(uint32_t v, int lane, uint32_t &total) {
  uint32_t incl = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t q = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += q;
  }
  total = __shfl_sync(kFull, incl, 31);
  return incl - v;
}

template <int kKeys>
__device__ __noinline__ void topk_small_row(const TopkArgs &a, const BatchShape &s, int b, int t,
                                            uint16_t *sl, int lane, bool acked, uint32_t ackv,
                                            bool dry) {
  static_assert(kKeys == 8 || kKeys == 16, "8 or 16 ids per lane (rows of 256 / 512 blocks)");
  const int past = s.past[b], tok = kTokensPerRequest * b + t;
  // dry (topk_small_row_warm): the select path of the widest small row, zero keys, no global
  // loads or stores; sl is the caller's free shared scratch
  const int C = dry ? 32 * kKeys : token_blocks(past, t);
  const int i0 = kKeys * lane;
  int *ids_g = a.ids + size_t(tok) * kTopK;
  uint32_t sel = 0u; // bit j: id i0 + j selected
  if (C <= kTrivialMaxBlocks) {
#pragma unroll
    for (int j = 0; j < kKeys; ++j)
      sel |= uint32_t(i0 + j < C) << j;
    // the trivial row: ids 0 .. C - 1, -1 padding
#pragma unroll
    for (int k = 0; k < kTopK / 32; ++k) {
      const int i = lane + 32 * k;
      if (!dry)
        ids_g[i] = i < C ? i : -1;
    }
  } else {
    const uint32_t *keys_t =
        a.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
    // the lane's keys as 16-B loads where a whole quad lies below C (a quarter of the L2 sector
    // requests of word loads; keys_t is 32-B aligned: the 4096-B aligned key region, key_prefix a
    // multiple of 8 score_stride words, score_stride a multiple of kScoreStrideAlign = 8), the
    // row's one partial quad by word loads below C: the same words as the word loads, none at or
    // beyond C read, the others 0
    static_assert(m3batch::kScoreStrideAlign % 4 == 0 && kKeys % 4 == 0, "whole key quads");
    uint32_t k[kKeys];
#pragma unroll
    for (int x = 0; x < kKeys / 4; ++x) {
      const int i = i0 + 4 * x;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (!dry) {
        if (i + 4 <= C) {
          v = __ldcg(reinterpret_cast<const uint4 *>(keys_t + i));
        } else {
          v.x = i + 0 < C ? __ldcg(keys_t + i + 0) : 0u;
          v.y = i + 1 < C ? __ldcg(keys_t + i + 1) : 0u;
          v.z = i + 2 < C ? __ldcg(keys_t + i + 2) : 0u;
        }
      }
      k[4 * x + 0] = v.x;
      k[4 * x + 1] = v.y;
      k[4 * x + 2] = v.z;
      k[4 * x + 3] = v.w;
    }
    const ForcePlan fp = force_plan(C, a.force_begin, a.force_end);
    const int needed = fp.rank;
    // the per-id loops below run once per row (instruction fetch bounds them): rolled, the key
    // registers rotating down where a loop reads them
    uint32_t mem = 0u, frc = 0u;
#pragma unroll 1
    for (int j = 0; j < kKeys; ++j) {
      const int i = i0 + j;
      const bool in = i < C; // (predicated: no branch in the loop)
      mem |= uint32_t(in && radix_member(i, fp)) << j;
      frc |= uint32_t(in && forced_id(i, fp)) << j;
    }
    uint32_t sure = fp.select_forced ? 0u : frc, eqm = 0u;
    int eq_needed = 0;
    if (needed > 0) {
      // T = the needed-th largest member key (1 <= needed <= the members): every bit above the
      // highest bit in which the smallest and the largest member key differ is T's, so the search
      // starts below that common prefix (the same T as the search from bit 31, fewer warp counts)
      uint32_t kmx = 0u, kmn = 0xffffffffu;
#pragma unroll
      for (int j = 0; j < kKeys; ++j) {
        const bool m = ((mem >> j) & 1u) != 0u;
        kmx = m ? max(kmx, k[j]) : kmx;
        kmn = m ? min(kmn, k[j]) : kmn;
      }
      kmx = __reduce_max_sync(kFull, kmx);
      kmn = __reduce_min_sync(kFull, kmn);
      const uint32_t kdiff = kmx ^ kmn;
      const int kbits = kdiff == 0u ? 0 : 32 - __clz(int(kdiff));
      uint32_t T = kbits >= 32 ? 0u : (kmx >> kbits) << kbits;
      // early end: with T's bits above `bit` fixed, every member lies in [T, T + 2^(bit + 1)),
      // lo members at or above T (lo >= needed) and hi at or above T + 2^(bit + 1) (hi < needed);
      // once a single member lies in that range (lo - hi == 1, so lo = needed), it is the
      // needed-th largest member, which the remaining steps would reach bit by bit: T takes the
      // smallest member key at or above T (the same T as the search to bit 0)
      int lo = int(__reduce_add_sync(kFull, uint32_t(__popc(mem)))), hi = 0;
      int bit = kbits - 1;
#pragma unroll 1
      for (; bit >= 0 && lo - hi > 1; --bit) {
        const uint32_t cand = T | (1u << bit);
        uint32_t c = 0u;
#pragma unroll
        for (int j = 0; j < kKeys; ++j)
          c += ((mem >> j) & 1u) & uint32_t(k[j] >= cand);
        const int g = int(__reduce_add_sync(kFull, c));
        if (g >= needed) {
          T = cand;
          lo = g;
        } else {
          hi = g;
        }
      }
      if (bit >= 0) {
        uint32_t mn = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < kKeys; ++j)
          mn = (((mem >> j) & 1u) != 0u && k[j] >= T) ? min(mn, k[j]) : mn;
        T = __reduce_min_sync(kFull, mn);
      }
      uint32_t gt = 0u;
#pragma unroll 1
      for (int j = 0; j < kKeys; ++j) {
        const uint32_t m = (mem >> j) & 1u;
        const uint32_t kj = k[0];
#pragma unroll
        for (int r = 0; r + 1 < kKeys; ++r)
          k[r] = k[r + 1];
        sure |= (m & uint32_t(kj > T)) << j;
        eqm |= (m & uint32_t(kj == T)) << j;
        gt += m & uint32_t(kj > T);
      }
      eq_needed = needed - int(__reduce_add_sync(kFull, gt));
    }
    uint32_t tot;
    int sb = int(small_excl_scan(uint32_t(__popc(sure)), lane, tot));
    int eb = int(small_excl_scan(uint32_t(__popc(eqm)), lane, tot));
    // the ids in id order (branch-free: one predicated store per id): a sure id at its slot
    // sb + min(eb, eq_needed), an equal id among the first eq_needed equal ones at sb + eb
#pragma unroll 1
    for (int j = 0; j < kKeys; ++j) {
      const bool sj = ((sure >> j) & 1u) != 0u;
      const bool ej = !sj && ((eqm >> j) & 1u) != 0u;
      const bool tj = ej && eb < eq_needed;
      const int slot = sj ? sb + imin(eb, eq_needed) : sb + eb;
      if ((sj || tj) && slot < kTopK && !dry)
        ids_g[slot] = i0 + j;
      sel |= (tj ? 1u : 0u) << j;
      sb += sj ? 1 : 0;
      eb += ej ? 1 : 0;
    }
    sel |= sure;
  }
  if (lane == 0 && !dry)
    a.lengths[tok] = C < kTopK ? C : kTopK;
  // publication: owner o = id % 8 = j % 8 (i0 is a multiple of 8). The (owner, slot)-sorted slot
  // rows: id i0 + j of owner o goes to its owner's base + the owner's ids before it in id order.
  uint32_t tot_o[kWorldRanks];
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    const int e = lane + 32 * q;
    if (e < 132)
      sl[e] = 0;
  }
  if constexpr (kKeys == 8) {
    // 8 ids per lane: one id per owner (j = o), slot (i0 + o) / 8 = lane; the owner's ids before
    // it are its lanes below in the owner's ballot (the same ranks as the scans below)
    uint32_t lt;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lt));
    uint32_t bo[kWorldRanks];
#pragma unroll
    for (int o = 0; o < kWorldRanks; ++o) {
      bo[o] = __ballot_sync(kFull, ((sel >> o) & 1u) != 0u);
      tot_o[o] = uint32_t(__popc(bo[o]));
    }
    __syncwarp();
    uint32_t base = 0u;
#pragma unroll
    for (int o = 0; o < kWorldRanks; ++o) {
      if (((sel >> o) & 1u) != 0u)
        sl[base + uint32_t(__popc(bo[o] & lt))] = uint16_t(lane);
      base += tot_o[o];
    }
    __syncwarp();
  } else {
    // the lane's count of owner o (0 .. 2: id i0 + o and i0 + o + 8) in byte o % 4 of word o / 4,
    // so two warp scans give every owner's exclusive prefix and total (a total is at most 64 <
    // 256: the byte sums never carry; the same sums as one scan per owner)
    static_assert(kKeys == 2 * kWorldRanks && kWorldRanks == 8 && 2 * 32 < 256,
                  "two ids per owner per lane; byte-packed owner counts never carry");
    uint32_t pre[kWorldRanks];
    {
      uint32_t cw[2] = {0u, 0u};
#pragma unroll
      for (int o = 0; o < kWorldRanks; ++o)
        cw[o >> 2] |= uint32_t(__popc(sel & ((1u << o) | (1u << (o + 8))))) << (8 * (o & 3));
      uint32_t tw[2], pw[2];
#pragma unroll
      for (int h = 0; h < 2; ++h)
        pw[h] = small_excl_scan(cw[h], lane, tw[h]);
#pragma unroll
      for (int o = 0; o < kWorldRanks; ++o) {
        pre[o] = (pw[o >> 2] >> (8 * (o & 3))) & 0xffu;
        tot_o[o] = (tw[o >> 2] >> (8 * (o & 3))) & 0xffu;
      }
    }
    uint32_t base[kWorldRanks];
    base[0] = 0u;
#pragma unroll
    for (int o = 1; o < kWorldRanks; ++o)
      base[o] = base[o - 1] + tot_o[o - 1];
    // the slot of id i0 + j: owner j & 7's base and prefix (rk rotating left, owner j & 7 in
    // rk[0]); id i0 + j, j >= 8, follows its owner's id i0 + j - 8 of the same lane
    uint32_t rk[kWorldRanks];
#pragma unroll
    for (int o = 0; o < kWorldRanks; ++o)
      rk[o] = base[o] + pre[o];
    __syncwarp();
#pragma unroll 1
    for (int j = 0; j < kKeys; ++j) {
      if ((sel >> j) & 1u) {
        const uint32_t rank = rk[0] + (j >= 8 ? ((sel >> (j - 8)) & 1u) : 0u);
        sl[rank] = uint16_t((i0 + j) / kWorldRanks);
      }
      const uint32_t r0 = rk[0];
#pragma unroll
      for (int r = 0; r + 1 < kWorldRanks; ++r)
        rk[r] = rk[r + 1];
      rk[kWorldRanks - 1] = r0;
    }
    __syncwarp();
  }
  // the warp's records follow the ranks' reads of the slot's previous selection: lanes 0 .. 6
  // complete the ACK poll begun at the unit's start (ack_acquire), the warp barrier orders every
  // lane's record stores behind their acquires (the CTA's first publication of the call only)
  if (!acked && !dry) {
    if (lane < m3ia::kWorld - 1)
      ack_acquire(a.acks, lane, ackv, a.pub);
    __syncwarp();
  }
  // lane r < 23 forms record r once (r = 0: the owner counts and the head word; r >= 1: six u16
  // slots) and stores it to the seven attention ranks
  constexpr int kRecs = m3ia::arena::kSelRecPerTok;
  static_assert(kRecs <= 32, "one record per lane");
  if (lane < kRecs) {
    uint32_t w0, w1, w2;
    if (lane == 0) {
      w0 = tot_o[0] | (tot_o[1] << 8) | (tot_o[2] << 16) | (tot_o[3] << 24);
      w1 = tot_o[4] | (tot_o[5] << 8) | (tot_o[6] << 16) | (tot_o[7] << 24);
      w2 = m3ia::arena::sel_head_word2(m3batch::selection_count(past, t), C);
    } else {
      const uint32_t *words = reinterpret_cast<const uint32_t *>(sl + 6 * (lane - 1));
      w0 = words[0];
      w1 = words[1];
      w2 = words[2];
    }
    if (!dry) {
#pragma unroll
      for (int peer = 1; peer < m3ia::kWorld; ++peer)
        st_rec(a.sel[peer] + (size_t(tok) * kRecs + lane) * 16, w0, w1, w2, a.pub);
    }
  }
  __syncwarp();
}
// One whole warp (the SCORE loader warp of a call whose TOPK runs at CTA width and holds small
// requests, once its last SCORE units are issued): the small-row coder run once dry (zero keys; no
// global loads or stores; its slot rows in sl, the loader's own owner join slab), so that the CTA's
// small TOPK units at the end of the call find its instructions in the SM's instruction cache (the
// coder runs once per row: instruction fetch, not the arithmetic, bounds it).
// Only the widths the call's small rows use are run dry (topk_small_request: 8 ids per lane for a
// row of at most 256 blocks, 16 otherwise; a request's rows grow with the token index, so its first
// and last rows tell its widths); nothing when the call has no small request. Out of line (one
// warp, once per call).
__device__ __noinline__ void topk_small_row_warm(const TopkArgs &a, const BatchShape &s,
                                                 uint16_t *sl, int lane) {
  bool w8 = false, w16 = false;
  for (int b = lane; b < s.n_requests; b += 32)
    if (request_small(s.past[b])) {
      w8 = w8 || token_blocks(s.past[b], 0) <= 32 * 8;
      w16 = w16 || token_blocks(s.past[b], kTokensPerRequest - 1) > 32 * 8;
    }
  w8 = __any_sync(kFull, w8);
  w16 = __any_sync(kFull, w16);
  if (w8)
    topkc::topk_small_row<8>(a, s, 0, 0, sl, lane, true, 0u, true);
  if (w16)
    topkc::topk_small_row<16>(a, s, 0, 0, sl, lane, true, 0u, true);
}

// All 256 consumer threads: the small request b (kPathSmall), warp t its row t.
__device__ __forceinline__ void topk_small_request(const TopkArgs &a, const BatchShape &s, int b,
                                                   uint8_t *scratch, int tid) {
  const int lane = tid & 31, warp = tid >> 5;
  // the slot's previous selection has been read by every attention rank (the CTA's first
  // publication of the call polls the seven ACKs, as topk_publish); one value per warp
  // (__all_sync: a lane that read either flag unset makes its warp poll), so topk_small_row's
  // branch around the poll and its warp barrier is warp-uniform
  const bool acked = __all_sync(kFull, s_acks_ok != 0 || topk::acks_early_seen());
  // every warp's lanes 0 .. 6 read the ACKs now (relaxed); each warp completes the poll and takes
  // the acquire before its row's records (topk_small_row)
  uint32_t ackv = 0u;
  if (!acked && lane < m3ia::kWorld - 1)
    ackv = ack_load_relaxed(a.acks, lane);
  uint16_t *sl =
      reinterpret_cast<uint16_t *>(scratch + kPublishOff + uint32_t(warp) * kSmallSlotsBytes);
  // the row's width: 8 ids per lane for C <= 256 (warp-uniform: one row per warp)
  if (token_blocks(s.past[b], warp) <= 32 * 8)
    topkc::topk_small_row<8>(a, s, b, warp, sl, lane, acked, ackv, false);
  else
    topkc::topk_small_row<16>(a, s, b, warp, sl, lane, acked, ackv, false);
  consumer_sync();
  // every warp has passed its acquire: the CTA's ACK flag (read by the next unit's threads behind
  // the claim step's barriers)
  if (tid == 0 && !acked)
    s_acks_ok = 1;
}

// All 256 consumer threads: TOPK unit u of the call; publishes and clears once the token's last
// unit is done. bar: the CTA's mbarrier (topk_cta_init), parity: its phase, advanced here.
__device__ __noinline__ void topk_unit_run(const TopkArgs &a, const BatchShape &s, int u,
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
  bool gm_done = false; // the streaming select zeroed the token's group-maximum row
  if (tu.path == kPathSmall) {
    topkc::topk_small_request(a, s, b, scratch, tid);
    return;
  }
  // the CTA's first publication of the call: threads 0 .. 6 read the ACKs now (relaxed), so that
  // the round trip overlaps the selection; topk_publish completes the poll and takes the acquire
  uint32_t ackv = 0u;
  if (s_acks_ok == 0 && tid < m3ia::kWorld - 1 && !topk::acks_early_seen())
    ackv = ack_load_relaxed(a.acks, tid);
  if (tu.path == kPathTrivial) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid] = tid < C ? tid : -1;
    if (tid == 0)
      *len_g = C;
    consumer_sync();
  } else if (tu.path == kPathStreaming) {
    gm_done = topk_select_streaming(
        keys_t, a.group_max + size_t(tok) * size_t(a.sum_stride), C, a.force_begin, a.force_end,
        scratch, tid, lane, warp, false,
        topk_clears_group_max(past) ? a.group_max + size_t(tok) * size_t(a.sum_stride) : nullptr,
        int(m3batch::group_stride(past)));
  } else if (tu.path == kPathCompact) {
    topk_select_compact(keys_t, ghist, fine_t, C, a.force_begin, a.force_end, scratch, bar, parity,
                        tid, lane, warp);
    parity ^= 1u;
  } else if constexpr (policy::kSegQuarter) {
    // (quarter rows: N <= 16 only, no call of this instance)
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
  topkc::topk_publish(a, ids, m3batch::selection_count(past, t), C, tok, scratch, tid, ackv);
  topkc::topk_clear_rows(a, past, t, tok, tid, gm_done);
}

// One thread per CTA, before the first unit: the CTA's TOPK mbarrier (parity 0 next) and the
// call's ACK flag.
__device__ __forceinline__ void topk_cta_init(uint64_t *bar) {
  mbar_init(smem_u32(bar), 1);
  mbar_fence_init();
  s_acks_ok = 0;
}

} // namespace topkc
} // namespace m3idxb
