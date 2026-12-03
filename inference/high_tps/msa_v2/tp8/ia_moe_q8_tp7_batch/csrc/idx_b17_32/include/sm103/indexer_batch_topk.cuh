#pragma once
// TOPK of the rank-0 multi-request index kernel: the 128 selected blocks of every token and their
// selection records to the seven attention ranks.
// Units (indexer_batch_shape.cuh topk_unit_decode, LPT request order, a request's streaming tokens
// first): per token t of request b with C = row_blocks(past_b, t) visible blocks
//   trivial   C <= 128: ids 0 .. C - 1;
//   small     128 < C <= 256 (kSmallMaxBlocks): one key per thread, the threshold key found by an
//             8-bit radix select over shared per-level histograms, ending at the first level whose
//             bucket is taken whole (topk_select_small; SCORE counts no histogram for these rows);
//   compact   256 < C <= 16384 (kCompactMaxBlocks): the row staged in shared memory by one bulk
//             copy (topk_stage_compact); one pass over the staged row counts the compact fine
//             row ((key >> 16) & 2047) and the top-digit span (SCORE counts no histogram); the
//             top and second 8-bit digits come from the fine row, or from two digit passes over
//             the row when two top digits alias in it (topk_pass12_wide); then the 16-bit
//             threshold bucket is refined on a list (topk_bucket_select) or by the 8-bit
//             refinement over the row (topk_refine);
//   streaming C > 16384: the long-history select over SCORE's group maxima (one per 16 blocks),
//             the full-row passes as its fallback.
// One unit per token (no quarter split: this segment's calls have N >= 136,
// indexer_batch_policy.h). The selection -- the forced windows (force_begin / force_end), the
// radix select of the largest 32-bit keys with ties taken in id order, ascending ids -- is that of
// the single-request stack (topk_select and topk_select_streaming,
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh), computed by the paths below; only the
// row addresses are per request: keys at the key region + key_prefix[b] + t * score_stride(past_b),
// histograms, group maxima, ids and lengths by token.
// Claims: a call whose TOPK units fit one round of the grid (topk_direct_call) claims them directly
// behind the requests' SCORE tickets (topk_claim_direct: the ticket continues as the request's
// claim counter; a unit is claimed only from a request whose SCORE is complete); other calls use
// the ready queue: the last SCORE arrival of request b (or the call's entry for a request without
// SCORE) reserves its TOPK units at the tail and stores each entry (unit + 1) with a release; a
// worker takes a ticket h = atomicAdd(head) while head < tail (one atomic per claim, no retry),
// runs the unit once entry h is stored and clears it; until then the ticket is pending and the
// worker does other work. Either way a claimed unit never waits for SCORE, and every unit of a call
// is claimed within the call. No TOPK unit is assigned to a CTA (the designated streaming request's
// units are queued and claimed like every other unit; the designated CTAs -- the last
// policy::kStreamDesignatedCtas = four -- take no SCORE unit and run the streaming select's code
// once dry, indexer_batch_body.cuh designated_dry, then claim).
// Publication: every unit polls the seven ACKs (ACK == pub - 1) at its start on the record lanes
// (consumer threads 128 .. 253, eighteen per rank; a paired unit on lanes 0..27 of each of its
// group's four warps, sixteen per rank), while the select runs; the token's unit ranks the ids by
// (owner, slot) and the lanes that acquired rank p's ACK store the token's 23 records (tag pub)
// into rank p's selection region; then it clears the group maxima SCORE wrote for the token (rows
// of an any-long request; SCORE counts no histogram row: indexer_batch_shape.cuh token_counted, so
// topk_clear_rows clears none).
// Shared memory (op scratch): keys [0, 64 KiB), the histograms, ids and words of the select,
// the fine-row stage at 76 KiB and its per-lane dummy words (TOPK's words end at 86,144 B,
// kFineDummyEnd, static_assert); one mbarrier per CTA (topk_cta_init) whose parity the
// caller carries across units. A doubled compact unit's second token (topk_double_run) uses the
// SCORE ring region for its row and select scratch (below 86,144 B from the region's base) and a
// second mbarrier at op scratch kTopkBar2Off. A CTA takes TOPK units only after its SCORE loop has
// taken the sentinel stage (indexer_batch_body.cuh index_tail), so no SCORE bulk copy is in flight
// into either region while a unit runs.
#include "indexer_batch_shape.cuh"
#include "indexer_ia_m3_sync.cuh"

namespace m3idxb {
namespace topk {

using namespace m3idx; // the indexer primitives (barriers, bulk copies, loads, stores)
static_assert(m3ia::kWorld == 8, "eight ranks: rank0 and seven attention ranks");

constexpr unsigned kFull = 0xffffffffu;
constexpr int kMaxBlocks = 16384; // keys staged in shared memory (compact rows)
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
static_assert(kCompactMaxBlocks <= kMaxBlocks && kCompactMaxBlocks <= 64 * kConsumerThreads &&
                  kCompactMaxBlocks <= 0xffff,
              "a compact row fits the key area, 64 ids per thread and the 16-bit prefix sums");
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
  return (i < p.nb) | (i >= p.ne); // both tests, no short-circuit branch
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

// One warp: in the 256-bin histogram h of a digit (h[d] = the members of the current bucket with
// digit d; 16-B aligned), the digit d holding the member of rank r (1 <= r <= the bucket's members,
// descending), the rank rr left inside d and d's population. Lane l holds digits 8 l .. 8 l + 7
// (two 16-B loads); the lanes' inclusive suffix sums from the top find the lane, then that lane
// walks its digits down. Every warp computes the same result from the same histogram.
__device__ __forceinline__ void small_digit_select(const int *h, int r, int &d, int &rr, int &pop,
                                                   int lane) {
  const int4 x = reinterpret_cast<const int4 *>(h)[2 * lane];
  const int4 y = reinterpret_cast<const int4 *>(h)[2 * lane + 1];
  const int c[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
  int tot = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    tot += c[j];
  int suf = tot; // members with a digit >= 8 lane
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_down_sync(kFull, suf, o);
    if (lane + o < 32)
      suf += t;
  }
  const int L = 31 - __clz(__ballot_sync(kFull, suf >= r)); // suf does not grow with the lane
  int rem = r - __shfl_sync(kFull, suf - tot, L);           // minus the members above lane L
  // the walk down the lane's eight digits as selects (no branch per digit): `above` is the members
  // of the lane's digits above j; the first j from the top with rem <= above + c[j] is the digit,
  // rem - above the rank left in it -- the same digit, rank and population as walking rem down
  // digit by digit
  int dd = 0, rr0 = 0, pp = 0, above = 0;
  bool found = false;
#pragma unroll
  for (int j = 7; j >= 0; --j) {
    const bool hit = !found && rem <= above + c[j];
    dd = hit ? 8 * L + j : dd;
    rr0 = hit ? rem - above : rr0;
    pp = hit ? c[j] : pp;
    found = found || hit;
    above += c[j];
  }
  d = __shfl_sync(kFull, dd, L);
  rr = __shfl_sync(kFull, rr0, L);
  pop = __shfl_sync(kFull, pp, L);
}

// The key loads of the digit histograms: a row staged in shared memory (the compact select) is read
// with plain loads; a row in global memory (the streaming select's full-row fallback) is stored by
// SCORE units of other CTAs during this call: L2-coherent loads.
template <bool kGlobalRow>
__device__ __forceinline__ uint4 topk_row_load4(const uint32_t *row, int vi) {
  if constexpr (kGlobalRow)
    return __ldcg(reinterpret_cast<const uint4 *>(row) + vi);
  else
    return reinterpret_cast<const uint4 *>(row)[vi];
}

template <bool kGlobalRow>
__device__ __forceinline__ uint32_t topk_row_load(const uint32_t *row, int i) {
  if constexpr (kGlobalRow)
    return __ldcg(row + i);
  else
    return row[i];
}

template <bool kGlobalRow>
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
#pragma unroll 2
    for (int vi = tid; vi < nvec; vi += kConsumerThreads) {
      const uint4 key = topk_row_load4<kGlobalRow>(row, vi);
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
        const uint32_t k = topk_row_load<kGlobalRow>(row, i);
        if (!filter || (k >> (shift + 8)) == prefix)
          atomicAdd(wh + int((k >> shift) & 255u), 1);
      }
    }
  } else {
#pragma unroll 1
    for (int base = warp * 32; base < n; base += kConsumerWarps * 32) {
      const int i = base + lane;
      if (i < n && radix_member(i, fp)) {
        const uint32_t k = topk_row_load<kGlobalRow>(row, i);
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

template <bool kGlobalRow>
__device__ __forceinline__ void topk_refine(const uint32_t *row, int n, const ForcePlan &fp,
                                            int *hist, int *whist, int *misc, int tid, int lane,
                                            int warp) {
#pragma unroll 1
  for (int shift = 8; shift >= 0; shift -= 8) {
    if (misc[2] >= misc[3])
      break;
    topk_digit_hist<kGlobalRow>(row, n, fp, shift, uint32_t(misc[0]), hist, whist, tid, lane, warp);
    topk_select_digit(hist, misc[2], shift, misc, lane, warp);
  }
}

__device__ __forceinline__ void topk_classify(uint32_t key, uint32_t thr, int shift, bool &sure,
                                              bool &eq) {
  const uint32_t kp = key >> shift;
  sure = kp > thr;
  eq = kp == thr;
}

// Extended rows (C > kCompactMaxBlocks), one CTA per token.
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

// The u-th of four registers by predicated selects: a rolled loop over u keeps the arrays in
// registers and holds one copy of the code that consumes them (the streaming select runs once per
// token, cold: its instruction fetch, not its arithmetic, bounds it).
static_assert(kSumLoads == 4 && kGroupLoads == 4, "pick4 selects one of four registers");
__device__ __forceinline__ uint4 pick4(const uint4 (&a)[4], int u) {
  uint4 r = a[0];
  r = u == 1 ? a[1] : r;
  r = u == 2 ? a[2] : r;
  r = u == 3 ? a[3] : r;
  return r;
}
__device__ __forceinline__ int pick4(const int (&a)[4], int u) {
  return u == 0 ? a[0] : u == 1 ? a[1] : u == 2 ? a[2] : a[3];
}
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
  // the classes without a per-key branch (the same tests, both sides evaluated)
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    const bool in = i < iend, mem = radix_member(i, fp);
    const uint32_t kp = key[j] >> 16;
    const bool rin = in & mem & radix;
    const bool sel = (rin & (kp > thr16)) | (in & !mem & !fp.select_forced);
    ms |= uint32_t(sel) << j;
    mc |= uint32_t(rin & (kp == thr16)) << j;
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

// Branch-free histogram counts of the streaming select (as the compact pass 1): a count is one
// red.shared at an address computed in the loop from the bin's shared address, an element that is
// not counted adds into its lane's dummy word past the compact fine row (the streaming select never
// uses that region; nothing reads the dummy words), so a counting loop carries no branch and no
// per-update address-space test (S2R) of a generic atomicAdd.
constexpr uint32_t kStreamDummyOff = kFineStageOff + kFineCompactTokBytes; // u32 [32]
static_assert(kStreamDummyOff >= kStreamGroupOff + uint32_t(kConsumerWarps) * kGroupCapW * 4u &&
                  kStreamDummyOff + 32u * 4u <= m3ia::kOpScratchBytes,
              "the streaming dummy words lie past every streaming-select word");
__device__ __forceinline__ void stream_red1(uint32_t a) {
  asm volatile("red.shared::cta.add.u32 [%0], %1;" ::"r"(a), "r"(1u) : "memory");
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
#pragma unroll 1
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint4 su = pick4(sv, u);
      const uint32_t m[4] = {su.x, su.y, su.z, su.w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit = (q < gs.q1) & (g < gs.ng) &
                         ((radix & (m[j] >= lo)) | (e < fp.nb) | (e + kIdxSumBlocks - 1 >= fp.ne));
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
      const bool reach = radix & (kmax >= lo);
      const bool maybe = bulk ? reach : ((i0 < iend) & (reach | (i0 < fp.nb) | (i0 + 3 >= fp.ne)));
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
      eq = ((en.x & kStreamSelBit) == 0u) & ((en.y >> shift) == thr);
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
  // the classes without a per-key branch (the same tests, both sides evaluated)
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = i0 + j;
    const bool in = i < iend, mem = radix_member(i, fp);
    const bool cand = in & mem & ((key[j] >> 16) >= lo16);
    const bool sel = in & !mem & !fp.select_forced;
    mc |= uint32_t(cand) << j;
    ms |= uint32_t(sel) << j;
    kmax = cand & (key[j] > kmax) ? key[j] : kmax;
  }
  const uint32_t fm = ms | mc;
  // the entries' positions from four ballots (one per key slot j): a lane's entries
  // follow those of the lanes below (exclusive prefix: the slots' ballots masked to the lanes
  // below), in slot order -- the same positions as the shuffle prefix scan of the per-lane counts
  // they replace, without its five dependent shuffles
  const uint32_t lt = stream_lanemask_lt();
  const uint32_t f0 = __ballot_sync(kFull, (fm & 1u) != 0u);
  const uint32_t f1 = __ballot_sync(kFull, (fm & 2u) != 0u);
  const uint32_t f2 = __ballot_sync(kFull, (fm & 4u) != 0u);
  const uint32_t f3 = __ballot_sync(kFull, (fm & 8u) != 0u);
  int pos = n + __popc(f0 & lt) + __popc(f1 & lt) + __popc(f2 & lt) + __popc(f3 & lt);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if ((fm >> j) & 1u) {
      if (pos < kStreamCapW)
        list[pos] = make_uint2(uint32_t(i0 + j) | (((ms >> j) & 1u) ? kStreamSelBit : 0u), key[j]);
      ++pos;
    }
  }
  n += __popc(f0) + __popc(f1) + __popc(f2) + __popc(f3);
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
#pragma unroll 1
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const int g0 = 4 * q;
      const uint4 su = pick4(sv, u);
      const uint32_t m[4] = {su.x, su.y, su.z, su.w};
      uint32_t hm = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int g = g0 + j;
        const int e = g * kIdxSumBlocks;
        const bool hit = (q < gs.q1) & (g < gs.ng) &
                         ((m[j] >= lo) | (e < fp.nb) | (e + kIdxSumBlocks - 1 >= fp.ne));
        hm |= (hit ? 1u : 0u) << j;
      }
      // the groups' positions from four ballots (one per group slot j), as in
      // stream_cand_quad: the same positions as the shuffle prefix scan they replace
      const uint32_t b0 = __ballot_sync(kFull, (hm & 1u) != 0u);
      const uint32_t b1 = __ballot_sync(kFull, (hm & 2u) != 0u);
      const uint32_t b2 = __ballot_sync(kFull, (hm & 4u) != 0u);
      const uint32_t b3 = __ballot_sync(kFull, (hm & 8u) != 0u);
      if ((b0 | b1 | b2 | b3) == 0u)
        continue;
      const uint32_t lt = stream_lanemask_lt();
      int pos = nh + __popc(b0 & lt) + __popc(b1 & lt) + __popc(b2 & lt) + __popc(b3 & lt);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((hm >> j) & 1u) {
          if (pos < kGroupCapW)
            glist[pos] = g0 + j;
          ++pos;
        }
      }
      nh += __popc(b0) + __popc(b1) + __popc(b2) + __popc(b3);
    }
#pragma unroll
    for (int u = 0; u < kSumLoads; ++u)
      sv[u] = nxt[u];
  }
  // no consumer barrier here: each warp loads the keys of its own groups (its group list
  // and its candidate list are its own scratch); a warp whose groups overflow its list reports a
  // list past kStreamCapW, which the caller's barrier and count check turn into the fallback
  const bool g_over = nh > kGroupCapW;
  nh = g_over ? kGroupCapW : nh;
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
#pragma unroll 1
    for (int u = 0; u < kGroupLoads; ++u)
      stream_cand_quad(pick4(kv, u), pick4(ia, u), count, fp, lo16, list, n, ns, nc, kmax, lane);
  }
  if (g_over)
    n = kStreamCapW + 1; // warp-uniform: the caller's count check falls back to the full rows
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
                     int lane, int warp, bool dry) {
  uint2 *list = reinterpret_cast<uint2 *>(scratch + kStreamListOff) + warp * kStreamCapW;
  int *cnt = reinterpret_cast<int *>(scratch + kStreamCntOff);
  const uint32_t lt = stream_lanemask_lt();
  const uint4 *sum4 = reinterpret_cast<const uint4 *>(sum);
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  uint4 *whist4 = reinterpret_cast<uint4 *>(whist);
  int *wh = whist + warp * 256;
  const uint32_t wh_s = smem_u32(wh);
  const uint32_t dum_s = smem_u32(scratch + kStreamDummyOff) + 4u * uint32_t(lane);

  // The largest pure-group maximum and the number of pure groups.
  whist4[tid] = zero;
  whist4[tid + kConsumerThreads] = zero;
  uint32_t gmax = 0u;
  int npure = 0;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll 1
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? pick4(sv, u) : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        const bool pure = (q < gs.q1) & (e >= fp.nb) & (e + kIdxSumBlocks <= fp.ne);
        gmax = pure & (m[j] > gmax) ? m[j] : gmax;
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
  if (!dry && (tot_pure < needed || top == 0u))
    return false;
  // The pure maxima by 16-bit prefix distance below the largest (bin 255 - d; d >= 255 in bin 0).
  // Bin 0 (the far-below maxima: nearly every group of a long row) is counted in a
  // register and added once per warp after the loop (one red.shared by lane 0 of the warp's sum),
  // instead of one same-address red.shared per group from every lane; bins 1 .. 255 per group. The
  // histogram is the same (integer counts).
  const uint32_t top16 = top >> 16;
  uint32_t bin0 = 0u;
#pragma unroll 1
  for (int qb = gs.q0; qb < gs.q1; qb += 32 * kSumLoads) {
#pragma unroll 1
    for (int u = 0; u < kSumLoads; ++u) {
      const int q = qb + 32 * u + lane;
      const uint4 v = qb == gs.q0 ? pick4(sv, u) : (q < gs.q1 ? __ldcg(sum4 + q) : zero);
      const uint32_t m[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = (4 * q + j) * kIdxSumBlocks;
        const bool pure = (q < gs.q1) & (e >= fp.nb) & (e + kIdxSumBlocks <= fp.ne);
        const uint32_t d = top16 - (m[j] >> 16);
        const bool far = pure & (d >= 255u);
        bin0 += far ? 1u : 0u;
        stream_red1(pure & !far ? wh_s + 4u * (255u - d) : dum_s);
      }
    }
  }
  bin0 = __reduce_add_sync(kFull, bin0);
  if (lane == 0 && bin0 != 0u)
    asm volatile("red.shared::cta.add.u32 [%0], %1;" ::"r"(wh_s), "r"(bin0) : "memory");
  consumer_sync();
  stream_hist_select(hist, whist, needed, misc, tid, lane, warp);
  const int da = misc[4];
  if (!dry && da <= 0)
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
  if (!dry && (over || tot_s != fp.forced || tot_c < needed))
    return false;
  // A list of at most one entry per consumer thread (the usual case: the group-maximum
  // bound keeps it near `needed` entries) is gathered in id order -- warp w's entries after those
  // of the warps below, each warp's in ascending id order -- and selected by the small select's
  // radix levels (topk_select_small: the members' digit histograms per 8-bit level from the top,
  // one consumer barrier each, until the level whose bucket is taken whole; then one ballot
  // placement), instead of the distance histogram, the two refinement digits and the placement
  // passes below (about a dozen consumer barriers of a cold code run on the call's critical
  // streaming unit). The same set and order: every forced entry (bit 31), the radix keys above the
  // threshold, and the first `left` keys equal to it in id order (ties: the smaller block id
  // first); the ids ascend. The level histograms are the first 4 x 256 warp-histogram words,
  // zeroed before the barrier above; each level uses its own, so none is cleared between levels.
  {
    int tot_n = 0;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      tot_n += cnt[w];
    // (a dry pass's row of kStreamDryBlocks keys lists at most that many entries: this path)
    if (tot_n <= kConsumerThreads) {
      int off = -1, wsrc = 0, base = 0;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int c = cnt[w];
        if (tid >= base && tid < base + c) {
          wsrc = w;
          off = tid - base;
        }
        base += c;
      }
      const uint2 en = off >= 0 ? (reinterpret_cast<const uint2 *>(scratch + kStreamListOff) +
                                   wsrc * kStreamCapW)[off]
                                : make_uint2(0u, 0u);
      const bool sure = off >= 0 && (en.x & kStreamSelBit) != 0u;
      const bool member = off >= 0 && !sure;
      const uint32_t key = en.y;
      uint32_t prefix = 0u;
      int shift = 0, left = needed;
      bool in_bucket = member;
#pragma unroll 1
      for (int l = 0; l < 4; ++l) {
        const int sh = 24 - 8 * l;
        const int *h = whist + 256 * l;
        stream_red1(in_bucket ? smem_u32(h + int((key >> sh) & 255u)) : dum_s);
        consumer_sync();
        int d, rr, pop;
        small_digit_select(h, left, d, rr, pop, lane);
        prefix = (prefix << 8) | uint32_t(d);
        shift = sh;
        in_bucket = in_bucket && ((key >> sh) & 255u) == uint32_t(d);
        left = rr;
        if (rr == pop) // every member of the bucket is taken (the same value in every thread)
          break;
      }
      const bool take = sure || (member && (key >> shift) > prefix);
      const unsigned ms = __ballot_sync(kFull, take);
      const unsigned me = __ballot_sync(kFull, in_bucket);
      if (lane == 0) {
        cnt[3 * kConsumerWarps + warp] = __popc(ms);
        cnt[4 * kConsumerWarps + warp] = __popc(me);
      }
      consumer_sync();
      int s_lo = __popc(ms & lt), e_lo = __popc(me & lt);
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        s_lo += w < warp ? cnt[3 * kConsumerWarps + w] : 0;
        e_lo += w < warp ? cnt[4 * kConsumerWarps + w] : 0;
      }
      if (take || (in_bucket && e_lo < left)) {
        const int pos = s_lo + imin(e_lo, left);
        if (pos < kTopK)
          ids[pos] = int(en.x & ~kStreamSelBit);
      }
      consumer_sync();
      return true;
    }
  }
  const int n_w = cnt[warp];
  // The threshold's 16-bit prefix among the listed keys (all >= lo16 << 16, the largest ktop).
  const uint32_t ktop16 = ktop >> 16;
#pragma unroll 1
  for (int p = lane; p < n_w; p += 32) {
    const uint2 en = list[p];
    const uint32_t d = ktop16 - (en.y >> 16);
    stream_red1(!(en.x & kStreamSelBit) ? wh_s + 4u * (d >= 255u ? 0u : 255u - d) : dum_s);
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
      const bool in = ((en.x & kStreamSelBit) == 0u) & ((en.y >> (shift + 8)) == prefix);
      stream_red1(in ? wh_s + 4u * ((en.y >> shift) & 255u) : dum_s);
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
      eq = ((en.x & kStreamSelBit) == 0u) & ((en.y >> shift) == thr);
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
// A unit's SCORE input is complete when the unit is claimed (its request's SCORE completion makes
// it claimable, directly or through the ready queue); the CTA's mbarrier is reused across units
// at the caller's parity.

// The compact fine histogram's count words of the ids that are not radix members: one per lane
// past the fine row (never read), so that pass 1 adds without a branch.
constexpr uint32_t kFineDummyOff = kFineStageOff + kFineCompactTokBytes;
constexpr uint32_t kFineDummyEnd = kFineDummyOff + 32u * 4u;
static_assert(kFineDummyEnd == 86144u && kFineDummyEnd <= 87040u,
              "TOPK's shared words end at 86,144, below NORM's barriers (87,040) and the SCORE "
              "pipeline words (88 KiB): indexer_batch_score.cuh");
static_assert(
    kStreamDummyOff == kFineDummyOff,
    "the streaming select's dummy words are the compact pass's (never read; units run one "
    "at a time per CTA)");
// One thread: adds 1 to the shared u32 at a.
__device__ __forceinline__ void red_add1_shared(uint32_t a) {
  asm volatile("red.shared::cta.add.u32 [%0], %1;" ::"r"(a), "r"(1u) : "memory");
}
// digit_select_warp over a 16-B aligned histogram, lane l's eight bins 255 - 8 l - j (j = 0 .. 7)
// read by two 16-B loads instead of eight 4-B loads (8-way bank conflicts); the same digit, rank.
__device__ __forceinline__ void digit_select_warp_v4(const int *hist, int rank, int &out_digit,
                                                     int &out_rank, int lane) {
  const int4 lo4 = *reinterpret_cast<const int4 *>(hist + 248 - 8 * lane); // bins 248 - 8 l .. + 3
  const int4 hi4 = *reinterpret_cast<const int4 *>(hist + 252 - 8 * lane); // bins 252 - 8 l .. + 3
  const int c[8] = {hi4.w, hi4.z, hi4.y, hi4.x, lo4.w, lo4.z, lo4.y, lo4.x};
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

// digit_select_warp_v4 with the walk on lane wl by selects (small_digit_select's form): `above` is
// the members of lane wl's digits before j; the first j with rem <= above + c[j] is the digit and
// rem - above the rank left in it (rem - every count when none: digit -1), broadcast by two
// shuffles -- the same digit and rank as digit_select_warp_v4 (rem = rank - the members of the
// lanes before wl, that walk's starting rank). The doubled compact unit's selects
// (pair2_digits_warp) use it; the single compact select keeps digit_select_warp_v4.
__device__ __forceinline__ void digit_select_warp_v4s(const int *hist, int rank, int &out_digit,
                                                      int &out_rank, int lane) {
  const int4 lo4 = *reinterpret_cast<const int4 *>(hist + 248 - 8 * lane); // bins 248 - 8 l .. + 3
  const int4 hi4 = *reinterpret_cast<const int4 *>(hist + 252 - 8 * lane); // bins 252 - 8 l .. + 3
  const int c[8] = {hi4.w, hi4.z, hi4.y, hi4.x, lo4.w, lo4.z, lo4.y, lo4.x};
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
  const int rem = rank - (incl - tot);
  int dd = -1, rr0 = 0, above = 0;
  bool found = false;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const bool hit = !found && rem <= above + c[j];
    dd = hit ? 255 - 8 * lane - j : dd;
    rr0 = hit ? rem - above : rr0;
    found = found || hit;
    above += c[j];
  }
  rr0 = found ? rr0 : rem - above;
  out_digit = __shfl_sync(kFull, dd, wl);
  out_rank = __shfl_sync(kFull, rr0, wl);
}

// The compact select's rare wide key range (out of line, so that the narrow path through the select
// is contiguous code): both digits counted from the staged row (misc[0] is still the 0 of
// topk_stage_compact).
// The plan is taken by value: a reference would keep the caller's plan (topk_select) in local
// memory, so every inlined radix_member / forced_id test of the select's row passes would re-read
// its words with local loads.
__device__ __noinline__ void topk_pass12_wide(const uint32_t *row, int count, const ForcePlan fp,
                                              int needed, int *hist, int *whist, int *misc, int tid,
                                              int lane, int warp) {
  topk_digit_hist<false>(row, count, fp, 24, 0u, hist, whist, tid, lane, warp);
  topk_select_digit(hist, needed, 24, misc, lane, warp);
  topk_digit_hist<false>(row, count, fp, 16, uint32_t(misc[0]), hist, whist, tid, lane, warp);
  topk_select_digit(hist, misc[2], 16, misc, lane, warp);
}
__device__ __forceinline__ void topk_pass12_compact(const uint32_t *row, int count,
                                                    const ForcePlan &fp, int needed,
                                                    uint8_t *scratch, int *hist, int *whist,
                                                    int *misc, uint32_t bar, uint32_t parity,
                                                    int tid, int lane, int warp) {
  // the compact fine histogram of the row's radix members (bins (key >> 16) & 2047), counted
  // below from the staged row: zero first (ordered before the counts by the barrier below; the
  // previous unit's readers of these words finished before the claim's barriers)
  int *fine = reinterpret_cast<int *>(scratch + kFineStageOff);
  static_assert(kFineCompactBins == 8 * kConsumerThreads && kFineStageOff % 16u == 0u,
                "two 16-B words of the fine histogram per thread");
  reinterpret_cast<uint4 *>(fine)[2 * tid] = make_uint4(0u, 0u, 0u, 0u);
  reinterpret_cast<uint4 *>(fine)[2 * tid + 1] = make_uint4(0u, 0u, 0u, 0u);
  if (tid == 0)
    mbar_wait(bar, parity);
  consumer_sync();
  if (needed > 0) {
    // the top digits of the radix members span [dmin, dmax] (one pass over the staged row): when
    // dmax - dmin < 8 no two of them alias in the compact fine row (bits 16 .. 26), so each
    // digit's count is the sum of its 256 fine bins and the second digit is the fine row's; else
    // both digits are counted from the row
    uint32_t dmin = 255u, dmax = 0u;
    {
      // branch-free: the membership of id i (radix_member) as one range test, the count as a shared
      // reduction at an address computed once (a non-member's into its lane's dummy word past the
      // fine row)
      const uint32_t fine_s = smem_u32(fine);
      const uint32_t dummy = (kFineDummyOff - kFineStageOff) + 4u * uint32_t(lane);
      const uint32_t span = uint32_t(fp.ne - fp.nb);
      const bool sel_forced = fp.select_forced != 0;
      const int nvec = count >> 2;
      // an unforced selection's vectors [v_lo, v_hi) hold radix members only (ids 4 v_lo .. 4
      // v_hi - 1 inside [nb, ne): v_lo = ceil(nb / 4), v_hi <= floor(ne / 4)): their keys are
      // counted without the per-key membership test; every other id -- [0, b_lo) and [4 v_hi,
      // count), the forced window's edges and the row's tail, or every id of a forced selection
      // (v_lo = v_hi = 0) -- one key per thread with the test (the same bins and digit range over
      // the same members; a non-member's count goes to the lane's dummy word)
      const int v_lo = sel_forced ? 0 : (fp.nb + 3) >> 2;
      const int v_hi = sel_forced ? 0 : imax(v_lo, imin(fp.ne >> 2, nvec));
      const int b_lo = imin(4 * v_lo, count), b_hi = 4 * v_hi;
#pragma unroll 1
      for (int vi = v_lo + tid; vi < v_hi; vi += kConsumerThreads) {
        const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
        const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t d = value[j] >> 24;
          dmin = umin(dmin, d);
          dmax = umax(dmax, d);
          red_add1_shared(fine_s + ((value[j] >> 14) & (kFineCompactMask << 2)));
        }
      }
#pragma unroll 1
      for (int k = tid; k < b_lo + (count - b_hi); k += kConsumerThreads) {
        const int i = k < b_lo ? k : b_hi + (k - b_lo);
        const uint32_t key = row[i];
        const bool mem = (uint32_t(i - fp.nb) < span) != sel_forced;
        const uint32_t d = key >> 24;
        dmin = mem && d < dmin ? d : dmin;
        dmax = mem && d > dmax ? d : dmax;
        red_add1_shared(fine_s + (mem ? (key >> 14) & (kFineCompactMask << 2) : dummy));
      }
    }
    dmin = __reduce_min_sync(kFull, dmin);
    dmax = __reduce_max_sync(kFull, dmax);
    if (lane == 0) {
      whist[warp] = int(dmin);
      whist[kConsumerWarps + warp] = int(dmax);
    }
    consumer_sync();
    if (warp == 0) {
      int lo = 255, hi = 0;
#pragma unroll
      for (int w = 0; w < kConsumerWarps; ++w) {
        lo = imin(lo, whist[w]);
        hi = imax(hi, whist[kConsumerWarps + w]);
      }
      const int *frow = reinterpret_cast<const int *>(scratch + kFineStageOff);
      if (hi - lo < 8) {
        // the top digit from hi down: each digit's members are its 256 fine bins
        int rank = needed, d1 = lo;
#pragma unroll 1
        for (int d = hi; d >= lo; --d) {
          // lane l sums bins l, l + 32, ... (an integer sum: the order is free; no bank conflict)
          const int *f = frow + ((d & 7) << 8) + lane;
          int c = 0;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            c += f[32 * k];
          c = int(__reduce_add_sync(kFull, uint32_t(c)));
          if (rank <= c || d == lo) {
            d1 = d;
            break;
          }
          rank -= c;
        }
        // the second digit inside d1 from its 256 fine bins, by the same warp (the select words
        // of both digits are published by the barrier below)
        const int *fr = frow + ((d1 & 7) << 8);
        int d2, r2;
        digit_select_warp_v4(fr, rank, d2, r2, lane);
        if (lane == 0) {
          misc[0] = (d1 << 8) | d2;
          misc[1] = 16;
          misc[2] = r2;
          misc[3] = fr[d2];
          misc[5] = 0;
        }
      } else if (lane == 0) {
        misc[5] = 1;
      }
    }
    consumer_sync();
    if (__builtin_expect(misc[5] != 0, 0))
      topk_pass12_wide(row, count, fp, needed, hist, whist, misc, tid, lane, warp);
  }
}

// One thread (tid 0): the select words, then the keys into shared memory (prestaged: the row's copy
// was issued by the caller on the same mbarrier: topk_unit_run's topk_stage_rows for the single and
// doubled compact units).
__device__ __forceinline__ void topk_stage_compact(const uint32_t *keys_t, int count, int needed,
                                                   uint8_t *scratch, int *misc, uint32_t bar,
                                                   bool prestaged) {
  misc[0] = 0;
  misc[1] = 16;
  misc[2] = needed;
  misc[3] = 0;
  misc[5] = 0;
  misc[26] = 0;
  misc[27] = 0;
  if (prestaged)
    return;
  fence_proxy_async_global();
  const uint32_t bytes = (uint32_t(count) * 4u + 15u) & ~15u;
  mbar_arrive_expect_tx(bar, bytes);
  bulk_g2s(smem_u32(scratch + kKeysOff), keys_t, bytes, bar);
}

// The compact select's refinement inside the bucket of the 16-bit threshold prefix (after the
// second digit; p16, r2 of its n2 members needed, 0 < r2 <= n2): one pass over the staged row
// classifies every id against p16 (forced ids of an unforced selection and members above p16:
// taken; members equal to p16: the bucket) and lists the bucket's members in ascending id order
// (each thread's contiguous ids behind the earlier threads' members); each listed member then
// counts the members ranked before it (a larger low half, or an equal one earlier in the list =
// a smaller id) and is taken when fewer than r2 are; the ids land in ascending order at ids. The
// set of the radix refinement over the row (topk_refine) and its classify pass: the members above
// the 32-bit threshold and the first equal members in id order (r2 == n2: every member of the
// bucket, the classify pass's take_all_equal). Returns false (nothing written) when the bucket
// exceeds the list. Four consumer barriers: the scan's, the list's, the selection ballots', the
// ids'.
constexpr int kBucketCap = kConsumerThreads;
constexpr uint32_t kBucketKeyOff = kFineStageOff;                   // u32 [kBucketCap]
constexpr uint32_t kBucketSelOff = kBucketKeyOff + kBucketCap * 4u; // u32 [kConsumerWarps]
static_assert(kBucketSelOff + kConsumerWarps * 4u <= kFineStageOff + kFineCompactTokBytes,
              "the bucket list lies in the fine-row stage (free after the second digit)");
static_assert(kBucketCap == 32 * kConsumerWarps, "one ballot word per warp of bucket entries");
__device__ __forceinline__ bool topk_bucket_select(const uint32_t *row, int count,
                                                   const ForcePlan &fp, uint32_t p16, int r2,
                                                   uint8_t *scratch, int *ids, uint32_t *wsum,
                                                   int tid, int lane, int warp) {
  uint32_t *bkey = reinterpret_cast<uint32_t *>(scratch + kBucketKeyOff);
  uint32_t *wsel = reinterpret_cast<uint32_t *>(scratch + kBucketSelOff);
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  // the thread's positions j (id i0 + j): the forced ids lie below fp.nb and from fp.ne on, so the
  // positions [lo, hi) are the unforced ids and the per-id membership tests become masks (radix
  // members: the unforced ids of an unforced selection, else the forced ids; forced ids of an
  // unforced selection are taken without a key); the loop classifies every key and the masks keep
  // the members' classes -- the same sure / eq bits as testing each id
  const auto low_bits = [](int n) -> uint64_t {
    return n >= 64 ? ~uint64_t(0) : (uint64_t(1) << n) - 1u;
  };
  const int lo = imin(imax(fp.nb - i0, 0), nitem), hi = imin(imax(fp.ne - i0, 0), nitem);
  const uint64_t unforced = low_bits(hi) & ~low_bits(lo);
  const uint64_t forced = low_bits(nitem) & ~unforced;
  const uint64_t member = fp.select_forced ? forced : unforced;
  // the classes of positions j < nitem as bit j of sure_cls (prefix above p16) and
  // eq_cls (prefix equal to p16), built from the last position down: each step shifts the class
  // bit in from the sign bit of p16 - kp (set exactly when kp > p16; both are 16-bit values) and of
  // (kp ^ p16) - 1 (set exactly when kp == p16) by one funnel shift per class
  uint32_t s_lo = 0u, s_hi = 0u, e_lo = 0u, e_hi = 0u;
#pragma unroll 4
  for (int j = nitem - 1; j >= 32; --j) {
    const uint32_t kp = row[i0 + j] >> 16;
    s_hi = __funnelshift_l(p16 - kp, s_hi, 1);
    e_hi = __funnelshift_l((kp ^ p16) - 1u, e_hi, 1);
  }
#pragma unroll 4
  for (int j = imin(nitem, 32) - 1; j >= 0; --j) {
    const uint32_t kp = row[i0 + j] >> 16;
    s_lo = __funnelshift_l(p16 - kp, s_lo, 1);
    e_lo = __funnelshift_l((kp ^ p16) - 1u, e_lo, 1);
  }
  const uint64_t sure_cls = (uint64_t(s_hi) << 32) | s_lo;
  const uint64_t eq_cls = (uint64_t(e_hi) << 32) | e_lo;
  const uint64_t sure_mask = (fp.select_forced ? uint64_t(0) : forced) | (sure_cls & member);
  const uint64_t eq_mask = eq_cls & member;
  // one block scan of (sure count << 16 | bucket count) (the warps' totals behind one barrier, each
  // thread adds the totals of the warps before it): the thread's first sure position sb, its first
  // bucket-list position eb, the bucket's population n2
  const uint32_t packed = (uint32_t(__popcll(sure_mask)) << 16) | uint32_t(__popcll(eq_mask));
  uint32_t incl = packed;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t p = __shfl_up_sync(kFull, incl, o);
    if (lane >= o)
      incl += p;
  }
  if (lane == 31)
    wsum[warp] = incl;
  consumer_sync();
  uint32_t before = 0u, total = 0u;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    const uint32_t ws = wsum[w];
    total += ws;
    before += w < warp ? ws : 0u;
  }
  const uint32_t excl = before + incl - packed;
  const int sb = int(excl >> 16), eb = int(excl & 0xffffu);
  const uint32_t n2 = total & 0xffffu;
  if (n2 > uint32_t(kBucketCap))
    return false; // CTA-uniform (n2 from the barrier-ordered totals): the row passes instead
  {
    uint32_t k = uint32_t(eb);
#pragma unroll 1
    for (uint64_t m = eq_mask; m; m &= m - 1u) {
      const int j = __ffsll(static_cast<long long>(m)) - 1;
      bkey[k++] = row[i0 + j] & 0xffffu;
    }
  }
  consumer_sync();
  // entry tid (the list is in id order) is taken when fewer than r2 entries rank before it: a
  // larger low half, or an equal one earlier in the list (a smaller id) -- the stable order of the
  // descending key, so the r2 entries taken are those the radix refinement over the two low
  // digits takes (the entries above its threshold, then its equal ones in id order up to the
  // rank); the warps' ballots of the taken entries (entry k: bit k % 32 of word k / 32)
  bool sel = false;
  if (tid < int(n2)) {
    const uint32_t v = bkey[tid];
    int rank = 0;
#pragma unroll 4
    for (int u = 0; u < int(n2); ++u) {
      const uint32_t f = bkey[u];
      rank += (f > v || (f == v && u < tid)) ? 1 : 0;
    }
    sel = rank < r2;
  }
  const uint32_t bal = __ballot_sync(kFull, sel);
  if (lane == 0)
    wsel[warp] = bal;
  consumer_sync();
  // the thread's taken ids in id order: its sure ids and its bucket entries eb .. that are taken;
  // the first lands at sb + the taken entries before eb (the threads' ids ascend with tid): the
  // exclusive prefix of the taken counts, without a second scan
  uint64_t take_mask = sure_mask;
  int sel_before = 0;
#pragma unroll 1
  for (int w = 0; w < (eb >> 5); ++w)
    sel_before += __popc(wsel[w]);
  if ((eb & 31) != 0)
    sel_before += __popc(wsel[eb >> 5] & ((1u << (eb & 31)) - 1u));
  {
    int k = eb;
#pragma unroll 1
    for (uint64_t m = eq_mask; m; m &= m - 1u) {
      const int j = __ffsll(static_cast<long long>(m)) - 1;
      if ((wsel[k >> 5] >> (k & 31)) & 1u)
        take_mask |= uint64_t(1) << j;
      ++k;
    }
  }
  int pos = sb + sel_before;
#pragma unroll 1
  for (uint64_t m = take_mask; m; m &= m - 1u) {
    const int j = __ffsll(static_cast<long long>(m)) - 1;
    if (pos < kTopK)
      ids[pos] = i0 + j;
    ++pos;
  }
  consumer_sync();
  return true;
}

// All 256 consumer threads: the compact select of one row; the ids land at scratch + kIdsOff. Out
// of line: the compact select is one dense code run (the streaming select is inline in
// topk_unit_run, behind an unlikely branch).
__device__ __noinline__ void topk_select(const uint32_t *__restrict__ keys_t, int count, int fb,
                                         int fe, uint8_t *scratch, uint32_t bar, uint32_t parity,
                                         bool prestaged, int tid, int lane, int warp) {
  const uint32_t *row = reinterpret_cast<const uint32_t *>(scratch + kKeysOff);
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  if (tid == 0)
    topk_stage_compact(keys_t, count, needed, scratch, misc, bar, prestaged);
  // the words above precede warp 0's select (lane 0 is tid 0)
  __syncwarp();
  topk_pass12_compact(row, count, fp, needed, scratch, hist, whist, misc, bar, parity, tid, lane,
                      warp);
  // the bucket of the 16-bit prefix refined on its list (misc words: barrier-ordered, uniform)
  if (needed > 0 && misc[1] == 16 && misc[2] <= misc[3] && misc[3] <= kBucketCap &&
      topk_bucket_select(row, count, fp, uint32_t(misc[0]), misc[2], scratch, ids, wsum, tid, lane,
                         warp))
    return;
  if (needed > 0)
    topk_refine<false>(row, count, fp, hist, whist, misc, tid, lane, warp);
  const uint32_t thr = uint32_t(misc[0]);
  const int shift = misc[1];
  const int equal_needed = imax(misc[2], 0);
  const bool take_all_equal = equal_needed >= misc[3];

  // up to 64 ids per thread (C <= kCompactMaxBlocks = 64 x 256)
  const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
  const int i0 = tid * items;
  const int nitem = imax(0, imin(items, count - i0));
  // the membership tests as masks over the thread's positions: forced
  // ids below fp.nb and from fp.ne on; radix members classified only when a rank is needed
  const auto low_bits = [](int n) -> uint64_t {
    return n >= 64 ? ~uint64_t(0) : (uint64_t(1) << n) - 1u;
  };
  const int lo = imin(imax(fp.nb - i0, 0), nitem), hi = imin(imax(fp.ne - i0, 0), nitem);
  const uint64_t unforced = low_bits(hi) & ~low_bits(lo);
  const uint64_t forced = low_bits(nitem) & ~unforced;
  const uint64_t member = needed > 0 ? (fp.select_forced ? forced : unforced) : uint64_t(0);
  uint64_t sure_cls = 0u, eq_cls = 0u;
#pragma unroll 4
  for (int j = 0; j < nitem; ++j) {
    bool sure, eq;
    topk_classify(row[i0 + j], thr, shift, sure, eq);
    const uint64_t bit = uint64_t(1) << j;
    if (sure)
      sure_cls |= bit;
    if (eq)
      eq_cls |= bit;
  }
  const uint64_t sure_mask = (fp.select_forced ? uint64_t(0) : forced) | (sure_cls & member);
  const uint64_t eq_mask = eq_cls & member;
  const uint32_t packed = (uint32_t(__popcll(sure_mask)) << 16) | uint32_t(__popcll(eq_mask));
  uint32_t total;
  const uint32_t pre = block_excl_sum(packed, total, wsum, lane, warp);
  int sb = int(pre >> 16), eb = int(pre & 0xffffu);
#pragma unroll 1
  for (uint64_t m = sure_mask | eq_mask; m; m &= m - 1u) {
    const int j = __ffsll(static_cast<long long>(m)) - 1;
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

// All 256 consumer threads: the streaming select's full-row passes (its fallback when the group
// maxima cannot list the candidates): the 8-bit digit selections of the threshold from the row
// itself, then the classify passes; the ids land at scratch + kIdsOff.
__device__ __noinline__ void topk_stream_full_rows(const uint32_t *__restrict__ scores_t, int count,
                                                   const ForcePlan fp, int needed, uint8_t *scratch,
                                                   int tid, int lane, int warp) {
  int *hist = reinterpret_cast<int *>(scratch + kHistOff);
  int *whist = reinterpret_cast<int *>(scratch + kWHistOff);
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *misc = reinterpret_cast<int *>(scratch + kMiscOff);
  uint32_t *wsum = reinterpret_cast<uint32_t *>(misc + 8);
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
#pragma unroll 1
  for (int j = 0; j < nitem; ++j) {
    const int i = i0 + j;
    const bool forced = forced_id(i, fp);
    bool sure = !fp.select_forced && forced;
    bool equal = false;
    if (radix_member(i, fp) && needed > 0)
      topk_classify(__ldcg(scores_t + i), thr, shift, sure, equal);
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
      topk_classify(__ldcg(scores_t + i), thr, shift, sure, equal);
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

// All 256 consumer threads: the long-history select of one row (keys and group maxima in global
// memory, stored by SCORE units of other CTAs during this call and ordered before this unit by the
// claim: every read of them, the full-row fallback's included, is L2-coherent); the ids land at
// scratch + kIdsOff. Out of line: one copy of its code serves the streaming units (topk_unit_run,
// dry = false) and the dry pass (topk_stream_dry, dry = true) that brings that code into the
// instruction caches and L2 on CTAs idle before their QKFIN items; its full-row fallback is out of
// line too. dry: the group-maximum path's data-dependent early exits are not taken, so the pass
// runs the hot path (group-maximum passes, the candidate listing, the short-list select) on
// whatever words it reads; its results stay in the scratch (ids, lists).
__device__ __noinline__ void topk_select_streaming(const uint32_t *__restrict__ scores_t,
                                                   const uint32_t *__restrict__ sum_t, int count,
                                                   int fb, int fe, uint8_t *scratch, int tid,
                                                   int lane, int warp, bool dry) {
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
                             gs, sv, tid, lane, warp, dry))
      return;
  }
  // Full-row passes (out of line: the group-maximum path above stays one dense code run)
  topk_stream_full_rows(scores_t, count, fp, needed, scratch, tid, lane, warp);
}

// All 256 consumer threads of a CTA that is idle until its QKFIN items, in a call with a streaming
// token: one dry run of topk_select_streaming, so that the streaming units' code is in L2 and in
// this SM's instruction caches before the call's streaming TOPK units run it (the kernel's code is
// cold at the call's start: their first run would fetch it from memory).
// src: kStreamDryBlocks + kStreamDryBlocks / kIdxSumBlocks words of a layer weight page (the PROJ
// unit pages: written by earlier launches, read-only in the call), read as the row's keys and its
// group maxima; values discarded. The pass writes only the TOPK words of the op scratch
// [0, kScratchEnd) and the streaming lists / counts / dummy words (as a streaming unit does); no
// global store, no ticket, no claim. It ends with every thread's proxy fence (its generic stores
// before a later async-proxy write of the same bytes) and a consumer barrier (the next phase's
// writers of these bytes start after every reader of the pass).
constexpr int kStreamDryBlocks = kConsumerThreads; // one 256-key row: 16 groups, one listing pass
static_assert(kStreamDryBlocks % kIdxSumBlocks == 0 && kStreamDryBlocks <= kConsumerThreads &&
                  kStreamDryBlocks <= kStreamCapW && kStreamDryBlocks / kIdxSumBlocks <= kGroupCapW,
              "the dry row lists at most one entry per consumer thread: the short-list path");
__device__ __forceinline__ void topk_stream_dry(const uint32_t *__restrict__ src, int fb, int fe,
                                                uint8_t *scratch, int tid) {
  topk_select_streaming(src, src + kStreamDryBlocks, kStreamDryBlocks, fb, fe, scratch, tid,
                        tid & 31, tid >> 5, true);
  fence_proxy_async();
  consumer_sync();
}

// All 256 consumer threads: the select of a small row (kTrivialMaxBlocks < count <=
// kSmallMaxBlocks: thread i holds key i); the ids land at scratch + kIdsOff. The threshold T is
// the needed-th largest key among the radix members of the forced plan, found by an 8-bit radix
// select from the most significant digit down: per level the members still in the bucket count
// their digit into that level's shared histogram (one shared atomic per thread), one barrier, then
// every warp reads the histogram and takes the same digit, the rank left inside it and its
// population. A level whose rank left equals its population ends the search: every member of that
// bucket is taken, the same set as the full 32-bit threshold (the needed-th key is the bucket's
// smallest, so every key equal to it is taken). The members above the bucket are taken, then the
// bucket's members in id order up to the rank left (the radix select's set and tie rule: the
// smaller block id first); forced ids of an unforced selection are taken without a key. The taken
// ids land in ascending id order: one barrier publishes the warps' counts of the taken-above and
// bucket members, the position of a taken id is its taken-above prefix plus min(its bucket prefix,
// rank left). The keys were stored by SCORE units of other CTAs and are ordered before this unit by
// the ready-queue entry's acquire (thread 0) and the claim's barrier: L2-coherent loads.
__device__ __forceinline__ void topk_select_small(const uint32_t *__restrict__ keys_t, int count,
                                                  int fb, int fe, uint8_t *scratch, int tid,
                                                  int lane, int warp) {
  static_assert(kSmallMaxBlocks == kConsumerThreads && kTopK <= kConsumerThreads,
                "one key and at most one id per thread");
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *wc = reinterpret_cast<int *>(scratch + kMiscOff);    // [2][kConsumerWarps]
  int *hist = reinterpret_cast<int *>(scratch + kWHistOff); // [4 levels][256 digits]
  static_assert(2 * kConsumerWarps * 4 <= 128, "the warp counts fit the misc words");
  static_assert(kConsumerWarps * 256 >= 4 * 256 && kWHistOff % 16u == 0u,
                "the four level histograms fit the warp-histogram words");
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const bool in = tid < count;
  const uint32_t key = in ? __ldcg(keys_t + tid) : 0u;
  const bool member = in && radix_member(tid, fp);
  // the four level histograms start at zero (thread tid: digit tid of each level); the previous
  // readers of these words finished before the claim's barrier
#pragma unroll
  for (int l = 0; l < 4; ++l)
    hist[256 * l + tid] = 0;
  consumer_sync();
  uint32_t prefix = 0u; // the bucket: members with key >> shift == prefix
  int shift = 0;
  int left = needed; // rank left inside the bucket
  bool in_bucket = member;
  if (needed > 0) {
#pragma unroll 1
    for (int l = 0; l < 4; ++l) {
      const int sh = 24 - 8 * l;
      int *h = hist + 256 * l;
      if (in_bucket)
        atomicAdd(h + int((key >> sh) & 255u), 1);
      consumer_sync();
      int d, rr, pop;
      small_digit_select(h, left, d, rr, pop, lane);
      prefix = (prefix << 8) | uint32_t(d);
      shift = sh;
      in_bucket = in_bucket && ((key >> sh) & 255u) == uint32_t(d);
      left = rr;
      if (rr == pop) // every member of the bucket is taken (the same value in every thread)
        break;
    }
  }
  const bool above = needed > 0 && member && (key >> shift) > prefix;
  const bool eq = needed > 0 && in_bucket;
  const bool sure = (in && !fp.select_forced && forced_id(tid, fp)) || above;
  const unsigned lt = (1u << lane) - 1u;
  const unsigned ms = __ballot_sync(kFull, sure);
  const unsigned me = __ballot_sync(kFull, eq);
  if (lane == 0) {
    wc[warp] = __popc(ms);
    wc[kConsumerWarps + warp] = __popc(me);
  }
  consumer_sync();
  int s_lo = __popc(ms & lt), e_lo = __popc(me & lt);
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    s_lo += w < warp ? wc[w] : 0;
    e_lo += w < warp ? wc[kConsumerWarps + w] : 0;
  }
  if (sure || (eq && e_lo < left)) {
    const int pos = s_lo + imin(e_lo, left);
    if (pos < kTopK)
      ids[pos] = tid;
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
  uint32_t *ready;            // [kReadyEntries] queue entries (unit + 1; 0: empty)
  uint32_t *head;             // queue head (claim word of the call)
  uint32_t *tail;             // queue tail (claim word of the call)
  uint8_t *sel[m3ia::kWorld]; // rank p's main IA arena + kSelRec (p = 1 .. 7)
  const uint32_t *acks;       // rank0's control page + kAck: word p = the ACK of rank p
  uint32_t pub;               // the call's publication epoch (the records' tag)
  int force_begin, force_end;
  uint32_t
      *ticket_s;     // [kMaxB] request b's SCORE ticket (direct calls: then its TOPK claim counter)
  uint32_t *stamp_s; // [kMaxB] = epoch once request b's SCORE is complete (direct calls: stored
                     // by the claimer of its first TOPK unit)
  uint32_t epoch;    // the call's epoch (stamp value)
};

__device__ __forceinline__ int lpt_position(const BatchShape &s, int b) {
  int i = 0;
  while (s.lpt[i] != b)
    ++i;
  return i;
}

// Direct claims (calls whose TOPK units fit one round of the grid: topk_units <= kGrid,
// call-uniform): no ready queue. Request b's SCORE ticket ticket_s[b] (indexer_batch_score.cuh
// score_flush) continues as the claim counter of its TOPK units: it counts the request's SCORE unit
// arrivals up to U_b = request_score_units (0 for a request without SCORE: every token trivial),
// then every TOPK claim of the request adds 1, so a value v with U_b <= v < U_b + n_b (n_b: the
// request's TOPK units, topk_prefix) says that every SCORE unit of the request is complete and its
// units v - U_b .. n_b - 1 are unclaimed; v >= U_b + n_b says every unit of the request is claimed.
// The call's last CTA resets the B tickets at its exit (indexer_batch_body.cuh, beside the other
// counting tickets). A SCORE arrival cannot follow a claim: a claim is issued only after its
// claimer read v >= U_b (the claimable test before the atomic), and the arrivals sum to exactly
// U_b. Calls with more TOPK units than CTAs keep the ready queue (one atomic per claim, without
// a direct claim step's read of the B counters).
__device__ __forceinline__ bool topk_direct(const BatchShape &s) { return topk_direct_call(s); }

// One thread: the TOPK units of request b into the ready queue (after its SCORE completion, or at
// the call's entry when it has no SCORE); nothing in a call of direct claims.
__device__ __forceinline__ void topk_enqueue_request(const TopkArgs &a, const BatchShape &s,
                                                     int b) {
  const int i = lpt_position(s, b);
  const int u0 = s.topk_prefix[i], n = s.topk_prefix[i + 1] - u0;
  if (n == 0 || topk_direct(s))
    return; // (a call of direct claims queues nothing; the designated streaming
            // request's units are queued like every other request's)

  const uint32_t base = atomicAdd(a.tail, uint32_t(n));
  // one release fence for the n entries (fence.acq_rel.gpu then strong relaxed stores: a release
  // pattern for each entry; a claimer's ld.acquire of its entry synchronizes with it), instead of a
  // fenced store per entry; called by the request's completing SCORE arrival (score_flush), the
  // same fence is that arrival's acquire of the request's earlier arrivals (the arrival read a
  // value of their release sequence), so the entries carry the SCORE results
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
// took_last (thread 0's state): the CTA took the call's last ticket (head reached the unit count
// with its atomic); *last (all threads): the same, so the CTA leaves after that ticket's unit
// without another poll (every unit is claimed).
// head_hint (thread 0's): the queue head read during the CTA's previous unit (0: none); the head
// only grows within a call, so a hint at or past the unit count proves every unit claimed without
// another probe (ready-queue calls).
__device__ __forceinline__ int topk_claim_queue(const TopkArgs &a, const BatchShape &s,
                                                int &pending, bool &has_pending, bool &took_last,
                                                bool &last, uint32_t head_hint, int tid) {
  __shared__ int s_unit, s_pending, s_last;
  if (tid == 0) {
    const uint32_t total = uint32_t(topk_queue_units(s)); // the queued units
    int r = kTopkNoneReady;
    if (pending < 0 && head_hint >= total) {
      r = kTopkAllClaimed;
    } else if (pending < 0) {
      // head and tail in one round trip (both only grow within a call; a tail read after the
      // head only widens the window, a pending ticket covers an entry not stored yet)
      const uint32_t h = ld_relaxed_gpu(a.head);
      const uint32_t tl = ld_relaxed_gpu(a.tail);
      if (h >= total) {
        r = kTopkAllClaimed;
      } else if (h < tl) {
        // the entry at the observed head, read (relaxed) in the same round trip as the ticket's
        // atomic: when the ticket is that entry and it is stored, the fence makes the relaxed read
        // an acquire of the enqueuer's release pattern (fence.acq_rel, then the relaxed store)
        const uint32_t spec = ld_relaxed_gpu(a.ready + h);
        const uint32_t t = atomicAdd(a.head, 1u);
        if (t < total) {
          pending = int(t);
          took_last = took_last || t + 1u == total;
          if (t == h && spec != 0u) {
            fence_acquire_gpu();
            st_relaxed_gpu(a.ready + pending, 0u);
            r = int(spec - 1u);
            pending = -1;
          }
        } else {
          r = kTopkAllClaimed;
        }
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
    s_last = took_last;
  }
  consumer_sync();
  const int u = s_unit;
  has_pending = s_pending != 0;
  last = s_last != 0;
  consumer_sync();
  return u;
}

// Lane i (< B) of consumer warp 0 in a direct call: LPT position i, its request's ticket bounds.
struct ClaimLane {
  int b;      // request lpt[i] (0 for i >= B)
  uint32_t u; // U_b: its SCORE units
  uint32_t n; // n_b: its TOPK units (0 for i >= B)
  bool lng;   // the request has a streaming token (its units are the call's longest)
};
__device__ __forceinline__ ClaimLane claim_lane(const BatchShape &s, int lane) {
  ClaimLane c{0, 0u, 0u, false};
  if (lane < s.n_requests) {
    c.b = s.lpt[lane];
    const int past = s.past[c.b];
    c.u = uint32_t(request_score_units(past, s.score_width));
    c.n = uint32_t(s.topk_prefix[lane + 1] - s.topk_prefix[lane]);
    c.lng = request_any_long(past);
  }
  return c;
}
// this instance's calls hold at most kBMax <= 32 requests (the entry's check_call traps on any
// other request count before any work, indexer_batch_shape.cuh batch_shape_fill_warp)
static_assert(m3batch::seg::ThisRange::kBMax <= 32, "one lane of consumer warp 0 per request");

// The lane's claim counter, relaxed (consumer warp 0; 0 for lanes past the call's requests).
__device__ __forceinline__ uint32_t claim_read(const TopkArgs &a, const BatchShape &s, int lane) {
  return lane < s.n_requests ? ld_relaxed_gpu(a.ticket_s + s.lpt[lane]) : 0u;
}
// claim attempts per step of a direct call: an attempt whose atomic finds its request claimed out
// by other CTAs (they read the same value) reads the counters again
constexpr int kTopkClaimTries = 4;

// All 256 consumer threads, one claim step of a direct call; consumer warp 0 works, lane i on LPT
// position i. Each attempt reads the B counters in one round trip (relaxed); the step returns
// kTopkAllClaimed when every unit is claimed, kTopkNoneReady when no request is claimable;
// otherwise one lane takes a unit of a claimable request (requests with a streaming token first,
// else spread over the claimable requests by the CTA index) with one atomicAdd on its counter --
// only after it read a claimable value (the claimable test before the atomic) -- and, when the
// atomic's value is still below U_b + n_b, issues fence.acquire.gpu: the atomic read a value of
// the release sequence of the request's last SCORE arrival (every arrival is an
// atom.add.release.gpu issued after its accounting thread's ld.acquire.cta of the consumers' done
// count; later RMWs, the claims included, continue the sequence), so every key and group maximum
// of the request's SCORE units is visible to the claimer, and the consumer barrier below orders
// them for the CTA. An atomic past U_b + n_b (other CTAs took the last units first) takes nothing
// and the step tries again (at most kTopkClaimTries reads).
// hint (each lane of warp 0): its counter read during the CTA's previous unit (0: none); the
// counters only grow within a call, so hints that show every request claimed out prove every unit
// claimed without a read. *last (all threads): the step took the call's last unit (every other
// request was claimed out at the read), so the CTA leaves after it without another step.
// *left (all threads): the units not yet claimed at the step's last read (the exit rule's
// estimate; 0 with kTopkAllClaimed).
__device__ __forceinline__ int topk_claim_direct(const TopkArgs &a, const BatchShape &s,
                                                 uint32_t hint, bool &last, int &left, int tid,
                                                 int cta) {
  __shared__ int s_unit, s_last, s_left;
  if (tid < 32) {
    const int lane = tid;
    const ClaimLane c = claim_lane(s, lane);
    int r = kTopkNoneReady, lst = 0, lft = 0;
    if (__all_sync(kFull, hint >= c.u + c.n)) {
      r = kTopkAllClaimed;
    } else {
#pragma unroll 1
      for (int k = 0; k < kTopkClaimTries; ++k) {
        const uint32_t v = claim_read(a, s, lane);
        const bool claimable = c.n != 0u && v >= c.u && v < c.u + c.n;
        const uint32_t li = v < c.u ? c.n : v < c.u + c.n ? c.u + c.n - v : 0u;
        lft = int(__reduce_add_sync(kFull, li));
        if (lft == 0) {
          r = kTopkAllClaimed;
          break;
        }
        uint32_t m = __ballot_sync(kFull, claimable);
        if (m == 0u)
          break;
        const uint32_t ml = __ballot_sync(kFull, claimable && c.lng);
        m = ml != 0u ? ml : m;
        uint32_t mk = m; // the (cta mod |m|)-th claimable lane
#pragma unroll 1
        for (int j = cta % __popc(m); j > 0; --j)
          mk &= mk - 1u;
        const int pick = __ffs(int(mk)) - 1;
        int got = -1, gl = 0;
        if (lane == pick) {
          const uint32_t t = atomicAdd(a.ticket_s + c.b, 1u);
          if (t < c.u + c.n) {
            fence_acquire_gpu();
            // the request's first TOPK unit (exactly one claim returns U_b): the call's protocol
            // word stamp_s[b] (scored requests, as the ready-queue calls' completing arrival)
            if (t == c.u && c.u != 0u)
              st_relaxed_gpu(a.stamp_s + c.b, a.epoch); // no reader within the call
            got = s.topk_prefix[lane] + int(t - c.u);
            gl = uint32_t(lft) == li && t + 1u == c.u + c.n ? 1 : 0;
          }
        }
        got = __shfl_sync(kFull, got, pick);
        gl = __shfl_sync(kFull, gl, pick);
        if (got >= 0) {
          r = got;
          lst = gl;
          break;
        }
      }
    }
    if (lane == 0) {
      s_unit = r;
      s_last = lst;
      s_left = r == kTopkAllClaimed ? 0 : lft;
    }
  }
  consumer_sync();
  const int u = s_unit;
  last = s_last != 0;
  left = s_left;
  consumer_sync();
  return u;
}

// The claim step of the call (call-uniform): direct claims (topk_direct) or the ready queue. hint:
// a direct call's per-lane counters (warp 0) or the queue head (thread 0) read during the CTA's
// previous unit; *left: a direct call's exit-rule estimate (queue calls: -1, may_leave reads the
// queue head).
__device__ __forceinline__ int topk_claim(const TopkArgs &a, const BatchShape &s, int &pending,
                                          bool &has_pending, bool &took_last, bool &last, int &left,
                                          uint32_t hint, int tid, int cta) {
  if (topk_direct(s)) {
    has_pending = false;
    return topk_claim_direct(a, s, hint, last, left, tid, cta);
  }
  left = -1;
  return topk_claim_queue(a, s, pending, has_pending, took_last, last, hint, tid);
}
// The hint read before a unit's publication (topk_claim's all-claimed test): a direct call's
// claim counters (lanes of consumer warp 0), else the queue head (thread 0); relaxed, its round
// trip overlaps the publication.
__device__ __forceinline__ uint32_t topk_hint_read(const TopkArgs &a, const BatchShape &s,
                                                   int tid) {
  if (topk_direct(s))
    return tid < 32 ? claim_read(a, s, tid) : 0u;
  return tid == 0 ? ld_relaxed_gpu(a.head) : 0u;
}

// The CTA's exit arrival (indexer_batch_body.cuh run): producer thread kConsumerThreads arrives on
// the call's exit counter (cta_exit) once the four producer warps have finished their roles (named
// barrier 2) and the consumers have signalled s_exit_go: they take no further claim step and touch
// no claim word or counting ticket again. Consumer thread 0 signals it (once: s_exit_signaled, its
// own word) at a claim step that took the call's last TOPK unit, before that unit, which then reads
// no hint (indexer_batch_body.cuh index_tail, no_hint); else as soon as a unit's claim hint proves
// every TOPK unit of the call claimed -- the claim step after that unit then returns
// kTopkAllClaimed from the hint alone, without a global access -- so the exit counter's round trip
// overlaps the unit's record stores (the hint's reads are issued after the select, its test runs
// behind the publication's ranking: the publications' after_rank); otherwise at the end of the
// CTA's index work (indexer_batch_body.cuh).
__shared__ __align__(8) uint64_t s_exit_go;
__shared__ uint32_t s_exit_signaled;
__device__ __forceinline__ void topk_exit_signal(int tid) {
  if (tid == 0 && s_exit_signaled == 0u) {
    s_exit_signaled = 1u;
    mbar_arrive(smem_u32(&s_exit_go));
  }
}
// Consumer warp 0 (the other threads return), after a unit's hint read (behind the publication's
// ranking, its after_rank callback): the claim step's all-claimed test on the same hint
// (topk_claim_direct: every lane's counter at or past U_b + n_b; topk_claim_queue: thread 0's head
// at or past the queued units -- a running unit holds no pending ticket), then the early signal.
__device__ __forceinline__ void topk_exit_early(const BatchShape &s, uint32_t hint, int tid) {
  if (tid < 32) {
    bool all;
    if (topk_direct(s)) {
      const ClaimLane c = claim_lane(s, tid);
      all = __all_sync(kFull, hint >= c.u + c.n);
    } else {
      all = __shfl_sync(kFull, hint, 0) >= uint32_t(topk_queue_units(s));
    }
    if (all)
      topk_exit_signal(tid);
  }
}

// The ACK lanes of a paired small unit (topk_pair_run): lanes 0 .. 27 of every warp of each pair
// group; lane l of group warp wl acquires the ACK of rank ack_peer(l) = l % 7 + 1 (sixteen lanes
// per rank over the group) and later stores that rank's records 4 wl + l / 7 and 4 wl + l / 7 + 16
// (< 23) of the group's token: every store of a selection record to rank p is issued by a thread
// that itself acquired rank p's ACK (ACK == pub - 1: the slot's previous selection has been read by
// rank p; a peer acknowledges pub only after every record of the call, so the condition holds from
// the first observation to the call's last publication). Single-token units use the record lanes
// below.
constexpr int kAckLanesPerPeer = 4;
constexpr int kAckLanes = kAckLanesPerPeer * (m3ia::kWorld - 1);
static_assert(
    kAckLanes <= 32,
    "the ACK lanes of a pair group warp are lanes of that warp, which also stores the records");
__host__ __device__ constexpr int ack_peer(int lane) { return lane % (m3ia::kWorld - 1) + 1; }
// The ACK lanes of a pair group's warps, each its rank's ACK, in two steps: topk_ack_read at the
// unit's start issues a relaxed read of the word (no wait: the value is first used after the
// select, so its round trip overlaps the select instead of delaying the warp's own key loads and
// its arrival at the select's first barrier); topk_wait_acks before the publication re-reads
// (relaxed) until the value allows the publication (ACK == pub - 1), then fence.acquire.sys: the
// relaxed read that observed the peer's release, then the acquire fence, in the lane that
// stores that rank's records.
__device__ __forceinline__ uint32_t topk_ack_load(const TopkArgs &a, int lane) {
  uint32_t v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(a.acks + ack_peer(lane))
               : "memory");
  return v;
}
__device__ __forceinline__ uint32_t topk_ack_read(const TopkArgs &a, int lane) {
  return lane < kAckLanes ? topk_ack_load(a, lane) : 0u;
}
__device__ __forceinline__ void topk_wait_acks(const TopkArgs &a, int lane, uint32_t previous) {
  if (lane < kAckLanes) {
    while (!m3ia::publish_allowed(previous, a.pub))
      previous = topk_ack_load(a, lane);
    asm volatile("fence.acquire.sys;" ::: "memory");
  }
  __syncwarp();
}

// The record lanes of a single-token unit: consumer threads kRecTid0 .. + kRecLanes - 1 (warps
// 4..7, idle during the publication's rank step), lane k = tid - kRecTid0 acquires the ACK of rank
// k % 7 + 1 (eighteen lanes per rank) and stores that rank's records k / 7 and k / 7 + 18 (< 23):
// at most two records per lane. Every store of a selection record to rank p is issued by a thread
// that itself acquired rank p's ACK (relaxed reads, then fence.acquire.sys), in program order; the
// paired units keep the ACK lanes above.
constexpr int kRecTid0 = kConsumerThreads / 2;
constexpr int kRecPerPeer = 18;
constexpr int kRecLanes = kRecPerPeer * (m3ia::kWorld - 1);
static_assert(kRecTid0 + kRecLanes <= kConsumerThreads && kRecTid0 % 32 == 0 &&
                  kRecPerPeer < m3ia::arena::kSelRecPerTok &&
                  2 * kRecPerPeer >= m3ia::arena::kSelRecPerTok,
              "every record of every rank on one or two record lanes, inside warps 4..7");
__host__ __device__ constexpr int rec_peer(int k) { return k % (m3ia::kWorld - 1) + 1; }
__device__ __forceinline__ uint32_t topk_rec_ack_read(const TopkArgs &a, int k) {
  uint32_t v = 0u;
  if (k >= 0 && k < kRecLanes)
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(a.acks + rec_peer(k))
                 : "memory");
  return v;
}
// Warps 4..7 (every lane: the __syncwarp): the record lanes' ACK wait, then the acquire fence.
__device__ __forceinline__ void topk_rec_wait_acks(const TopkArgs &a, int k, uint32_t previous) {
  if (k >= 0 && k < kRecLanes) {
    while (!m3ia::publish_allowed(previous, a.pub))
      asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                   : "=r"(previous)
                   : "l"(a.acks + rec_peer(k))
                   : "memory");
    asm volatile("fence.acquire.sys;" ::: "memory");
  }
  __syncwarp();
}

// All 256 consumer threads: the token's selection records (ids: ascending ids, count of them) to
// the seven attention ranks; the records of rank p are stored by the record lanes (kRecTid0 ..)
// that acquired rank p's ACK in topk_rec_wait_acks (the same threads, in program order).
// after_rank(): run by every consumer thread behind the ranking's last barrier, ahead of
// the record stores (the caller's all-claimed test on its claim hint, whose relaxed reads it issued
// after the select: their round trip overlaps the ACK wait and the ranking).
struct NoAfterRank {
  __device__ __forceinline__ void operator()() const {}
};
template <class AfterRank = NoAfterRank>
__device__ __forceinline__ void topk_publish(const TopkArgs &a, const int *ids, int count,
                                             int blocks, int tok, uint8_t *scratch, bool close,
                                             int tid, AfterRank &&after_rank = AfterRank{}) {
  auto *keys = reinterpret_cast<uint32_t *>(scratch + kPublishOff);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  static_assert(kPublishOff + (kTopK + 8) * 4 + 132 * 2 <= kIdsOff, "publication scratch");
  const int id = tid < count ? ids[tid] : -1;
  // The (owner, slot) order of the ids: owner = id % 8, slot = id / 8 (sel_owner / sel_slot), and
  // the ids ascend, so a token's ids of one owner already ascend in slot: rank(i) = the ids of the
  // smaller owners + the ids of owner(i) before i. Warps 0..3 hold the 128 ids (padding -1 last):
  // per warp the owner counts by ballots, the earlier ids of one's owner by match_any.
  static_assert(m3ia::kWorld == 8 && kTopK == 4 * 32, "eight owners; four warps of ids");
  int *wcnt = reinterpret_cast<int *>(keys); // [4 warps][8 owners] (the key words, unused here)
  const int lane = tid & 31, warp = tid >> 5;
  const int own = id >= 0 ? m3ia::arena::sel_owner(id) : m3ia::kWorld;
  int within = 0;
  if (warp < kTopK / 32) {
    const unsigned peers = __match_any_sync(kFull, own);
    within = __popc(peers & ((1u << lane) - 1u));
    unsigned mine = 0u;
#pragma unroll
    for (int o = 0; o < m3ia::kWorld; ++o) {
      const unsigned m = __ballot_sync(kFull, own == o);
      if (lane == o)
        mine = m;
    }
    if (lane < m3ia::kWorld)
      wcnt[warp * m3ia::kWorld + lane] = __popc(mine);
  }
  if (tid < 132)
    slots[tid] = 0;
  consumer_sync();
  if (tid < m3ia::kWorld) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < kTopK / 32; ++w)
      c += wcnt[w * m3ia::kWorld + tid];
    counts[tid] = uint32_t(c);
  }
  if (warp < kTopK / 32) {
    // rank = within + (the ids of the smaller owners) + (those of one's owner in the warps below),
    // by shuffles over the 32 counts (lane l holds wcnt[l / 8][l % 8]; integer sums, so the order
    // of the additions is free): short code for a block run once per unit
    const int v = wcnt[lane], lo = lane & 7, lw = lane >> 3;
    int tot = v + __shfl_xor_sync(kFull, v, 8); // owner lo's ids over the four warps
    tot += __shfl_xor_sync(kFull, tot, 16);
    int incl = tot; // inclusive scan over the owners (segments of eight lanes)
#pragma unroll
    for (int d = 1; d < m3ia::kWorld; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incl, d, m3ia::kWorld);
      incl += lo >= d ? t : 0;
    }
    int incw = v; // inclusive scan over the warps (lane stride 8)
#pragma unroll
    for (int d = 1; d < kTopK / 32; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incw, m3ia::kWorld * d);
      incw += lw >= d ? t : 0;
    }
    const int base = __shfl_sync(kFull, (incl - tot) + (incw - v),
                                 warp * m3ia::kWorld + (own < m3ia::kWorld ? own : 0));
    if (id >= 0)
      slots[within + base] = uint16_t(m3ia::arena::sel_slot(id));
  }
  consumer_sync();
  after_rank();
  // the records: record lane k stores records k / 7 and k / 7 + 18 of the token to rank
  // rec_peer(k), whose ACK it acquired (topk_rec_wait_acks); the words come from the scratch above
  // (counts, slots: complete behind the barrier)
  if (tid >= kRecTid0 && tid < kRecTid0 + kRecLanes) {
    const int k = tid - kRecTid0, peer = rec_peer(k);
    uint8_t *dst = a.sel[peer] + size_t(tok) * m3ia::arena::kSelRecPerTok * 16;
#pragma unroll 1
    for (int r = k / (m3ia::kWorld - 1); r < m3ia::arena::kSelRecPerTok; r += kRecPerPeer) {
      uint32_t w0, w1, w2;
      if (r == 0) {
        w0 = counts[0] | (counts[1] << 8) | (counts[2] << 16) | (counts[3] << 24);
        w1 = counts[4] | (counts[5] << 8) | (counts[6] << 16) | (counts[7] << 24);
        w2 = m3ia::arena::sel_head_word2(count, blocks);
      } else {
        const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (r - 1));
        w0 = words[0];
        w1 = words[1];
        w2 = words[2];
      }
      st_rec(dst + size_t(r) * 16, w0, w1, w2, a.pub);
    }
  }
  // a closing barrier only in calls with streaming tokens (there the next units should not start
  // beside the ACK lanes' record stores); elsewhere none is needed: the ACK lanes' reads
  // of counts / slots precede their arrival at the next consumer barrier (the next claim's, or the
  // exit's), which precedes any rewrite of that scratch
  if (close)
    consumer_sync();
}

// All 256 consumer threads: the records of a doubled unit's two tokens (topk_double_run; tokens
// tok0 and tok0 + 1): warps 0..3 rank token 0's ids and warps 4..7 token 1's by (owner, slot) --
// each half runs topk_publish's ranking on its token's scratch sc[g] -- behind the same two
// consumer barriers; then the record lanes (kRecTid0 ..), which acquired their ranks' ACKs
// (topk_rec_wait_acks), store token 0's records and then token 1's (the same words, tags and
// destinations as two topk_publish calls).
template <class AfterRank = NoAfterRank>
__device__ __forceinline__ void topk_publish2(const TopkArgs &a, const int *ids0, const int *ids1,
                                              int count0, int count1, int blocks0, int blocks1,
                                              int tok0, uint8_t *sc0, uint8_t *sc1, int tid,
                                              AfterRank &&after_rank = AfterRank{}) {
  static_assert(kConsumerWarps == 8 && kTopK == 4 * 32 && m3ia::kWorld == 8,
                "two halves of four id warps, eight owners");
  const int lane = tid & 31, warp = tid >> 5, g = warp >> 2, wg = warp & 3;
  const int tg = tid & (kTopK - 1); // the thread's id position in its half's token
  uint8_t *const scg = g == 0 ? sc0 : sc1;
  const int *const idsg = g == 0 ? ids0 : ids1;
  const int countg = g == 0 ? count0 : count1;
  auto *keys = reinterpret_cast<uint32_t *>(scg + kPublishOff);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  int *wcnt = reinterpret_cast<int *>(keys); // [4 warps][8 owners] (the key words, unused here)
  const int id = tg < countg ? idsg[tg] : -1;
  const int own = id >= 0 ? m3ia::arena::sel_owner(id) : m3ia::kWorld;
  const unsigned peers = __match_any_sync(kFull, own);
  const int within = __popc(peers & ((1u << lane) - 1u));
  unsigned mine = 0u;
#pragma unroll
  for (int o = 0; o < m3ia::kWorld; ++o) {
    const unsigned m = __ballot_sync(kFull, own == o);
    if (lane == o)
      mine = m;
  }
  if (lane < m3ia::kWorld)
    wcnt[wg * m3ia::kWorld + lane] = __popc(mine);
  slots[tg] = 0;
  if (tg < 132 - kTopK)
    slots[kTopK + tg] = 0;
  consumer_sync();
  if (tg < m3ia::kWorld) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < kTopK / 32; ++w)
      c += wcnt[w * m3ia::kWorld + tg];
    counts[tg] = uint32_t(c);
  }
  {
    // topk_publish's ranking on the half's four warps (wg in place of the warp)
    const int v = wcnt[lane], lo = lane & 7, lw = lane >> 3;
    int tot = v + __shfl_xor_sync(kFull, v, 8);
    tot += __shfl_xor_sync(kFull, tot, 16);
    int incl = tot;
#pragma unroll
    for (int d = 1; d < m3ia::kWorld; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incl, d, m3ia::kWorld);
      incl += lo >= d ? t : 0;
    }
    int incw = v;
#pragma unroll
    for (int d = 1; d < kTopK / 32; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incw, m3ia::kWorld * d);
      incw += lw >= d ? t : 0;
    }
    const int base = __shfl_sync(kFull, (incl - tot) + (incw - v),
                                 wg * m3ia::kWorld + (own < m3ia::kWorld ? own : 0));
    if (id >= 0)
      slots[within + base] = uint16_t(m3ia::arena::sel_slot(id));
  }
  consumer_sync();
  after_rank();
  if (tid >= kRecTid0 && tid < kRecTid0 + kRecLanes) {
    const int k = tid - kRecTid0, peer = rec_peer(k);
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      const uint8_t *sch = h == 0 ? sc0 : sc1;
      const auto *hcounts = reinterpret_cast<const uint32_t *>(sch + kPublishOff) + kTopK;
      const auto *hslots = reinterpret_cast<const uint16_t *>(hcounts + 8);
      const uint32_t hw2 =
          m3ia::arena::sel_head_word2(h == 0 ? count0 : count1, h == 0 ? blocks0 : blocks1);
      uint8_t *dst = a.sel[peer] + size_t(tok0 + h) * m3ia::arena::kSelRecPerTok * 16;
#pragma unroll 1
      for (int r = k / (m3ia::kWorld - 1); r < m3ia::arena::kSelRecPerTok; r += kRecPerPeer) {
        uint32_t w0, w1, w2;
        if (r == 0) {
          w0 = hcounts[0] | (hcounts[1] << 8) | (hcounts[2] << 16) | (hcounts[3] << 24);
          w1 = hcounts[4] | (hcounts[5] << 8) | (hcounts[6] << 16) | (hcounts[7] << 24);
          w2 = hw2;
        } else {
          const auto *words = reinterpret_cast<const uint32_t *>(hslots + 6 * (r - 1));
          w0 = words[0];
          w1 = words[1];
          w2 = words[2];
        }
        st_rec(dst + size_t(r) * 16, w0, w1, w2, a.pub);
      }
    }
  }
}

// All 256 consumer threads: clear the rows SCORE wrote for token t of request b.
__device__ __forceinline__ void topk_clear_rows(const TopkArgs &a, int past, int t, int tok,
                                                int tid) {
  if (topk_clears_hist(past, t)) {
    uint4 *f = reinterpret_cast<uint4 *>(a.fine + size_t(tok) * kFineCompactBins);
    f[tid] = make_uint4(0u, 0u, 0u, 0u);
    f[tid + kConsumerThreads] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (topk_clears_group_max(past)) {
    // 16-B stores: a row is group_stride(past) words, a multiple of four (request_table.h
    // rounds it up to whole groups of four), at a 16-B aligned address (the region starts on a 4
    // KiB boundary and the row pitch sum_stride = group_stride(max_context) is a multiple of four
    // too); a quarter of the scalar loop's store instructions on the streaming unit's tail
    uint4 *g = reinterpret_cast<uint4 *>(a.group_max + size_t(tok) * size_t(a.sum_stride));
#pragma unroll 1
    for (int i = tid; i < m3batch::group_stride(past) / 4; i += kConsumerThreads)
      g[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  static_assert(kCoarseBins == kConsumerThreads && kFineCompactBins == 8 * kConsumerThreads,
                "one coarse bin and eight fine bins per thread");
  static_assert(m3batch::group_stride(0) % 4 == 0 && m3batch::group_stride(4089) % 4 == 0 &&
                    m3batch::group_stride((1 << 20) - 8) % 4 == 0 && priv::kGroupMax % 16 == 0,
                "group-maximum rows: whole 16-B words at 16-B aligned addresses");
}

// The paired small unit (defined at the end of this header).
__device__ __noinline__ uint32_t topk_pair_run(const TopkArgs &a, const BatchShape &s, int b,
                                               int tok0, uint8_t *scratch, int tid, bool no_hint);

// ---- doubled compact units (indexer_batch_shape.cuh request_topk_doubled) ---------------------
// The second token's row and its select's scratch lie in the SCORE ring region (the dynamic shared
// memory past the op scratch): a CTA takes TOPK units only after its SCORE loop has taken the
// sentinel stage (indexer_batch_body.cuh index_tail), when every SCORE copy into the region has
// completed and no further one is issued; the second token's copy completes on the second TOPK
// mbarrier at op scratch kTopkBar2Off (above the SCORE pipeline words: indexer_batch_body.cuh
// static_asserts), initialised at the entry.
constexpr uint32_t kTopkScratch2Off = m3ia::kOpScratchBytes; // from the dynamic shared memory base
constexpr uint32_t kTopkBar2Off = 91u * 1024u;
static_assert(
    kFineDummyEnd <= m3ia::kRingBytes && kTopkBar2Off + 8u <= m3ia::kOpScratchBytes &&
        kTopkBar2Off % 8u == 0u,
    "the second token's select scratch fits the ring region; its mbarrier the op scratch");

// The doubled unit's two narrow selects in one pass of phases (topk_select_pair2): each
// phase of the single select's narrow path -- topk_pass12_compact's counting pass and digits, then
// topk_bucket_select's classification, scan, bucket list, ranks and id placement -- runs for token
// 0 and then token 1 behind one consumer barrier (seven barriers for both tokens instead of seven
// per token), and the two tokens' digit searches run on consumer warps 0 and 1 at once. Each loop
// body is one copy for both tokens (a rolled loop over k = 0, 1: the select's code size, not twice
// it, since a cold first run pays its instruction fetch). Per token every count, digit, bucket
// entry, rank and id position is computed by the same operations as topk_select's narrow path on
// the same staged row, at the single select's word offsets in scratch_k, so the ids are
// topk_select's. Rows prestaged at scratch_k + kKeysOff (the doubled unit's copies, issued by
// topk_unit_run's topk_stage_rows, on mbarriers bar_k, phases par_k). Returns true with both
// tokens' ids at scratch_k + kIdsOff; false when either token needs one of the single select's
// other paths (no radix member needed, a top-digit range of 8 or more, a bucket past kBucketCap):
// every such test reads plan words or barrier-ordered shared words, so the answer is the same in
// every thread, and the caller then runs topk_select on both prestaged rows (it zeroes and recounts
// its fine row; its wait on the row's mbarrier finds the phase this function waited complete).
__device__ __forceinline__ void pair2_count_row(const uint32_t *__restrict__ row, int count,
                                                const ForcePlan &fp, uint32_t fine_s, int tid,
                                                int lane, uint32_t &dmin, uint32_t &dmax) {
  // topk_pass12_compact's counting pass (the same members, bins and digit range)
  const uint32_t dummy = (kFineDummyOff - kFineStageOff) + 4u * uint32_t(lane);
  const uint32_t span = uint32_t(fp.ne - fp.nb);
  const bool sel_forced = fp.select_forced != 0;
  const int nvec = count >> 2;
  const int v_lo = sel_forced ? 0 : (fp.nb + 3) >> 2;
  const int v_hi = sel_forced ? 0 : imax(v_lo, imin(fp.ne >> 2, nvec));
  const int b_lo = imin(4 * v_lo, count), b_hi = 4 * v_hi;
#pragma unroll 1
  for (int vi = v_lo + tid; vi < v_hi; vi += kConsumerThreads) {
    const uint4 key = reinterpret_cast<const uint4 *>(row)[vi];
    const uint32_t value[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t d = value[j] >> 24;
      dmin = umin(dmin, d);
      dmax = umax(dmax, d);
      red_add1_shared(fine_s + ((value[j] >> 14) & (kFineCompactMask << 2)));
    }
  }
#pragma unroll 1
  for (int k = tid; k < b_lo + (count - b_hi); k += kConsumerThreads) {
    const int i = k < b_lo ? k : b_hi + (k - b_lo);
    const uint32_t key = row[i];
    const bool mem = (uint32_t(i - fp.nb) < span) != sel_forced;
    const uint32_t d = key >> 24;
    dmin = mem && d < dmin ? d : dmin;
    dmax = mem && d > dmax ? d : dmax;
    red_add1_shared(fine_s + (mem ? (key >> 14) & (kFineCompactMask << 2) : dummy));
  }
}
// One warp: topk_pass12_compact's warp-0 section for one token (its range, top digit and second
// digit from the fine row); lane 0 writes the token's misc words (misc[5] = 1: a wide range).
__device__ __forceinline__ void pair2_digits_warp(const int *whist, const int *frow, int needed,
                                                  int *misc, int lane) {
  int lo = 255, hi = 0;
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    lo = imin(lo, whist[w]);
    hi = imax(hi, whist[kConsumerWarps + w]);
  }
  if (hi - lo < 8) {
    int rank = needed, d1 = lo;
#pragma unroll 1
    for (int d = hi; d >= lo; --d) {
      const int *f = frow + ((d & 7) << 8) + lane;
      int c = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        c += f[32 * k];
      c = int(__reduce_add_sync(kFull, uint32_t(c)));
      if (rank <= c || d == lo) {
        d1 = d;
        break;
      }
      rank -= c;
    }
    const int *fr = frow + ((d1 & 7) << 8);
    int d2, r2;
    digit_select_warp_v4s(fr, rank, d2, r2, lane);
    if (lane == 0) {
      misc[0] = (d1 << 8) | d2;
      misc[1] = 16;
      misc[2] = r2;
      misc[3] = fr[d2];
      misc[5] = 0;
    }
  } else if (lane == 0) {
    misc[5] = 1;
  }
}
// inlined into its only caller, the out-of-line topk_double_run (the doubled unit runs once per
// CTA, cold at the call's start: no call into a separate instruction-fetch chain)
__device__ __forceinline__ bool topk_select_pair2(uint8_t *scratch0, uint8_t *scratch1, int count0,
                                                  int count1, int fb, int fe, uint32_t bar0,
                                                  uint32_t par0, uint32_t bar1, uint32_t par1,
                                                  int tid, int lane, int warp) {
  const ForcePlan fp0 = force_plan(count0, fb, fe), fp1 = force_plan(count1, fb, fe);
  if (fp0.rank <= 0 || fp1.rank <= 0)
    return false; // the plans' words: the same answer in every thread
  static_assert(kFineCompactBins == 8 * kConsumerThreads && kFineStageOff % 16u == 0u,
                "two 16-B words of each fine row per thread");
  // both fine rows at zero (the previous readers of these words finished before the claim's
  // barriers), ordered before the counts by the barrier below
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint4 *f = reinterpret_cast<uint4 *>((k == 0 ? scratch0 : scratch1) + kFineStageOff);
    f[2 * tid] = make_uint4(0u, 0u, 0u, 0u);
    f[2 * tid + 1] = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid == 0) {
    mbar_wait(bar0, par0);
    mbar_wait(bar1, par1);
  }
  consumer_sync();
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch0 : scratch1;
    uint32_t dmin = 255u, dmax = 0u;
    pair2_count_row(reinterpret_cast<const uint32_t *>(sc + kKeysOff), k == 0 ? count0 : count1,
                    k == 0 ? fp0 : fp1, smem_u32(sc + kFineStageOff), tid, lane, dmin, dmax);
    dmin = __reduce_min_sync(kFull, dmin);
    dmax = __reduce_max_sync(kFull, dmax);
    if (lane == 0) {
      int *wh = reinterpret_cast<int *>(sc + kWHistOff);
      wh[warp] = int(dmin);
      wh[kConsumerWarps + warp] = int(dmax);
    }
  }
  consumer_sync();
  if (warp < 2) {
    uint8_t *sc = warp == 0 ? scratch0 : scratch1;
    pair2_digits_warp(reinterpret_cast<const int *>(sc + kWHistOff),
                      reinterpret_cast<const int *>(sc + kFineStageOff),
                      warp == 0 ? fp0.rank : fp1.rank, reinterpret_cast<int *>(sc + kMiscOff),
                      lane);
  }
  consumer_sync();
  const int *misc0 = reinterpret_cast<const int *>(scratch0 + kMiscOff);
  const int *misc1 = reinterpret_cast<const int *>(scratch1 + kMiscOff);
  // the single select's bucket test per token (misc words: barrier-ordered, the same in every
  // thread)
  if (misc0[5] != 0 || misc1[5] != 0 || !(misc0[2] <= misc0[3] && misc0[3] <= kBucketCap) ||
      !(misc1[2] <= misc1[3] && misc1[3] <= kBucketCap)) {
    // the caller's fallback (topk_select on scratch0: thread 0's topk_stage_compact) rewrites
    // misc0's words: every thread's reads of them above precede the return by this consumer barrier
    // (the test is the same in every thread, so all 256 take it)
    consumer_sync();
    return false;
  }
  // topk_bucket_select per token k: the classification of the thread's contiguous ids, the packed
  // counts' warp scan (warp totals at misc_k + 8)
  uint64_t sure0 = 0u, eq0 = 0u, sure1 = 0u, eq1 = 0u;
  uint32_t pk0 = 0u, pk1 = 0u, in0 = 0u, in1 = 0u;
  int i00 = 0, i01 = 0;
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch0 : scratch1;
    const uint32_t *row = reinterpret_cast<const uint32_t *>(sc + kKeysOff);
    const ForcePlan fp = k == 0 ? fp0 : fp1;
    const int count = k == 0 ? count0 : count1;
    const uint32_t p16 = uint32_t(reinterpret_cast<const int *>(sc + kMiscOff)[0]);
    const int items = (count + kConsumerThreads - 1) / kConsumerThreads;
    const int i0 = tid * items;
    const int nitem = imax(0, imin(items, count - i0));
    const auto low_bits = [](int n) -> uint64_t {
      return n >= 64 ? ~uint64_t(0) : (uint64_t(1) << n) - 1u;
    };
    const int lo = imin(imax(fp.nb - i0, 0), nitem), hi = imin(imax(fp.ne - i0, 0), nitem);
    const uint64_t unforced = low_bits(hi) & ~low_bits(lo);
    const uint64_t forced = low_bits(nitem) & ~unforced;
    const uint64_t member = fp.select_forced ? forced : unforced;
    uint32_t s_lo = 0u, s_hi = 0u, e_lo = 0u, e_hi = 0u;
#pragma unroll 4
    for (int j = nitem - 1; j >= 32; --j) {
      const uint32_t kp = row[i0 + j] >> 16;
      s_hi = __funnelshift_l(p16 - kp, s_hi, 1);
      e_hi = __funnelshift_l((kp ^ p16) - 1u, e_hi, 1);
    }
#pragma unroll 4
    for (int j = imin(nitem, 32) - 1; j >= 0; --j) {
      const uint32_t kp = row[i0 + j] >> 16;
      s_lo = __funnelshift_l(p16 - kp, s_lo, 1);
      e_lo = __funnelshift_l((kp ^ p16) - 1u, e_lo, 1);
    }
    const uint64_t sure_mask =
        (fp.select_forced ? uint64_t(0) : forced) | (((uint64_t(s_hi) << 32) | s_lo) & member);
    const uint64_t eq_mask = ((uint64_t(e_hi) << 32) | e_lo) & member;
    const uint32_t packed = (uint32_t(__popcll(sure_mask)) << 16) | uint32_t(__popcll(eq_mask));
    uint32_t incl = packed;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t p = __shfl_up_sync(kFull, incl, o);
      if (lane >= o)
        incl += p;
    }
    if (lane == 31)
      reinterpret_cast<uint32_t *>(sc + kMiscOff)[8 + warp] = incl;
    if (k == 0) {
      sure0 = sure_mask;
      eq0 = eq_mask;
      pk0 = packed;
      in0 = incl;
      i00 = i0;
    } else {
      sure1 = sure_mask;
      eq1 = eq_mask;
      pk1 = packed;
      in1 = incl;
      i01 = i0;
    }
  }
  consumer_sync();
  // per token: the exclusive prefix (sure, bucket) and the bucket's population; the bucket list
  int sb0 = 0, eb0 = 0, sb1 = 0, eb1 = 0;
  uint32_t n2_0 = 0u, n2_1 = 0u;
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const uint32_t *wsum = reinterpret_cast<const uint32_t *>((k == 0 ? misc0 : misc1) + 8);
    uint32_t before = 0u, total = 0u;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      const uint32_t ws = wsum[w];
      total += ws;
      before += w < warp ? ws : 0u;
    }
    const uint32_t excl = before + (k == 0 ? in0 - pk0 : in1 - pk1);
    if (k == 0) {
      sb0 = int(excl >> 16);
      eb0 = int(excl & 0xffffu);
      n2_0 = total & 0xffffu;
    } else {
      sb1 = int(excl >> 16);
      eb1 = int(excl & 0xffffu);
      n2_1 = total & 0xffffu;
    }
  }
  if (n2_0 > uint32_t(kBucketCap) || n2_1 > uint32_t(kBucketCap)) {
    // barrier-ordered totals: the same answer in every thread (nothing listed yet); a
    // consumer barrier before the return, so every thread's reads of the misc words (the totals at
    // misc + 8, p16 at misc[0]) precede the fallback select's rewrites of them
    consumer_sync();
    return false;
  }
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch0 : scratch1;
    const uint32_t *row = reinterpret_cast<const uint32_t *>(sc + kKeysOff);
    uint32_t *bkey = reinterpret_cast<uint32_t *>(sc + kBucketKeyOff);
    const int i0 = k == 0 ? i00 : i01;
    uint32_t e = uint32_t(k == 0 ? eb0 : eb1);
#pragma unroll 1
    for (uint64_t m = k == 0 ? eq0 : eq1; m; m &= m - 1u) {
      const int j = __ffsll(static_cast<long long>(m)) - 1;
      bkey[e++] = row[i0 + j] & 0xffffu;
    }
  }
  consumer_sync();
  // the listed entries' selection (topk_bucket_select's rank), the warps' ballots per token
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch0 : scratch1;
    const uint32_t *bkey = reinterpret_cast<const uint32_t *>(sc + kBucketKeyOff);
    const int n2 = int(k == 0 ? n2_0 : n2_1);
    const int r2 = (k == 0 ? misc0 : misc1)[2];
    bool sel = false;
    if (tid < n2) {
      const uint32_t v = bkey[tid];
      int rank = 0;
#pragma unroll 4
      for (int u = 0; u < n2; ++u) {
        const uint32_t f = bkey[u];
        rank += (f > v || (f == v && u < tid)) ? 1 : 0;
      }
      sel = rank < r2;
    }
    const uint32_t bal = __ballot_sync(kFull, sel);
    if (lane == 0)
      reinterpret_cast<uint32_t *>(sc + kBucketSelOff)[warp] = bal;
  }
  consumer_sync();
  // the thread's taken ids of each token at their positions (topk_bucket_select's last pass)
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch0 : scratch1;
    const uint32_t *wsel = reinterpret_cast<const uint32_t *>(sc + kBucketSelOff);
    int *ids = reinterpret_cast<int *>(sc + kIdsOff);
    const int eb = k == 0 ? eb0 : eb1, i0 = k == 0 ? i00 : i01;
    const uint64_t eq_mask = k == 0 ? eq0 : eq1;
    uint64_t take_mask = k == 0 ? sure0 : sure1;
    int sel_before = 0;
#pragma unroll 1
    for (int w = 0; w < (eb >> 5); ++w)
      sel_before += __popc(wsel[w]);
    if ((eb & 31) != 0)
      sel_before += __popc(wsel[eb >> 5] & ((1u << (eb & 31)) - 1u));
    {
      int q = eb;
#pragma unroll 1
      for (uint64_t m = eq_mask; m; m &= m - 1u) {
        const int j = __ffsll(static_cast<long long>(m)) - 1;
        if ((wsel[q >> 5] >> (q & 31)) & 1u)
          take_mask |= uint64_t(1) << j;
        ++q;
      }
    }
    int pos = (k == 0 ? sb0 : sb1) + sel_before;
#pragma unroll 1
    for (uint64_t m = take_mask; m; m &= m - 1u) {
      const int j = __ffsll(static_cast<long long>(m)) - 1;
      if (pos < kTopK)
        ids[pos] = i0 + j;
      ++pos;
    }
  }
  consumer_sync();
  return true;
}

// All 256 consumer threads: the doubled unit of tokens tok0, tok0 + 1 of request b (both compact):
// both tokens' narrow selects in one pass of phases (topk_select_pair2; when either row needs
// another path, the single unit's topk_select per token, one after the other), then ids,
// publication, clears. Both rows are copied before the call (thread 0 of the inline caller
// topk_unit_run, topk_stage_rows) -- the first token's into the op scratch, then the second token's
// into the ring region (behind the claim's acquire and the claim step's consumer barrier, with
// fence.proxy.async.global: the single unit's pattern); the selects run with their rows prestaged.
// The record lanes read the ACKs at the start and complete the wait after both selects; both
// tokens' records are then published together (topk_publish2: the two tokens ranked on the two
// halves of the consumer warps behind the same two barriers). parity: bit 0 the first TOPK
// mbarrier's phase, bit 1 the second's; both advance. Returns the claim hint (topk_hint_read, read
// before the publication).
__device__ __noinline__ uint32_t topk_double_run(const TopkArgs &a, const BatchShape &s, int b,
                                                 int tok0, uint8_t *scratch, uint32_t bar,
                                                 uint32_t parity, int tid, bool no_hint) {
  const int lane = tid & 31, warp = tid >> 5;
  const int past = s.past[b], t0 = tok0 - kTokensPerRequest * b;
  const uint32_t *keys_r = a.keys + size_t(s.key_prefix[b]);
  const size_t stride = size_t(m3batch::score_stride(past));
  uint8_t *scratch2 = scratch + kTopkScratch2Off;
  const uint32_t bar2 = smem_u32(scratch + kTopkBar2Off);
  // both rows' copies are issued by the caller (topk_unit_run, topk_stage_rows) before this
  // out-of-line function's code is fetched; each select runs with its row prestaged
  // (topk_stage_compact writes only the select words)
  const uint32_t ack = topk_rec_ack_read(a, tid - kRecTid0);
  // both narrow selects in one pass of phases (topk_select_pair2); the single select per
  // token when either row needs another path
  const bool pair2 = topk_select_pair2(scratch, scratch2, token_blocks(past, t0),
                                       token_blocks(past, t0 + 1), a.force_begin, a.force_end, bar,
                                       parity & 1u, bar2, (parity >> 1) & 1u, tid, lane, warp);
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    uint8_t *sc = k == 0 ? scratch : scratch2;
    const int t = t0 + k, tok = tok0 + k;
    if (!pair2)
      topk_select(keys_r + size_t(t) * stride, token_blocks(past, t), a.force_begin, a.force_end,
                  sc, k == 0 ? bar : bar2, (parity >> k) & 1u, true, tid, lane, warp);
    const int *ids = reinterpret_cast<const int *>(sc + kIdsOff);
    if (tid < kTopK)
      a.ids[size_t(tok) * kTopK + tid] = ids[tid];
    if (tid == 0)
      a.lengths[tok] = kTopK;
  }
  // no_hint: the claim of this unit took the call's last TOPK unit and the exit signal is
  // given (indexer_batch_body.cuh index_tail): no hint read, no claim word read after the signal
  // the hint's relaxed reads are issued here (after the selects); its all-claimed test (and the
  // early exit signal) runs behind the publication's ranking, ahead of the record stores
  // (topk_publish2's after_rank), so consumer warp 0 does not wait for the reads' round trip before
  // the ranking
  const uint32_t hint = (!no_hint && tid < 32) ? topk_hint_read(a, s, tid) : 0u;
  if (tid >= kRecTid0)
    topk_rec_wait_acks(a, tid - kRecTid0, ack);
  // both tokens' records in one publication (the ids of each token behind its select's closing
  // barrier, which every thread passed)
  topk_publish2(a, reinterpret_cast<const int *>(scratch + kIdsOff),
                reinterpret_cast<const int *>(scratch2 + kIdsOff),
                m3batch::selection_count(past, t0), m3batch::selection_count(past, t0 + 1),
                token_blocks(past, t0), token_blocks(past, t0 + 1), tok0, scratch, scratch2, tid,
                [&] {
                  if (!no_hint)
                    topk_exit_early(s, hint, tid);
                });
#pragma unroll 1
  for (int k = 0; k < 2; ++k)
    topk_clear_rows(a, past, t0 + k, tok0 + k, tid);
  return hint;
}

// All 256 consumer threads: TOPK unit u of the call; publishes and clears once the token's last
// unit is done. bar: the CTA's mbarrier (topk_cta_init), parity: its phase, advanced here.
// head_hint: topk_hint_read's value (thread 0 the queue head, or the lanes of consumer warp 0 the
// direct claim counters), read relaxed before the unit's publication (its round trip overlaps the
// publication; topk_claim's all-claimed test).
// Thread 0 of a compact unit: the row copies of its n (1 or 2) tokens t0 .. t0 + n - 1 of request b
// (keys_r: the request's key rows, stride entries per token) into the key areas of the unit's
// select scratch (token 0: scratch on bar, token 1: the doubled unit's scratch2 on bar2), issued by
// the inline caller ahead of the out-of-line select's code fetch (the selects run prestaged); the
// same fence, bytes, destinations and mbarriers as topk_stage_compact / topk_double_run issued
// them: after the claim step's consumer barriers, which follow the claiming lane's
// fence.acquire.gpu.
__device__ __forceinline__ void topk_stage_rows(const uint32_t *keys_r, size_t stride, int past,
                                                int t0, int n, uint8_t *scratch, uint32_t bar) {
  fence_proxy_async_global();
#pragma unroll 1
  for (int k = 0; k < n; ++k) {
    const uint32_t bytes = (uint32_t(token_blocks(past, t0 + k)) * 4u + 15u) & ~15u;
    const uint32_t bk = k == 0 ? bar : smem_u32(scratch + kTopkBar2Off);
    mbar_arrive_expect_tx(bk, bytes);
    bulk_g2s(smem_u32((k == 0 ? scratch : scratch + kTopkScratch2Off) + kKeysOff),
             keys_r + size_t(t0 + k) * stride, bytes, bk);
  }
}

__device__ __forceinline__ void topk_unit_run(const TopkArgs &a, const BatchShape &s, int u,
                                              uint8_t *scratch, uint32_t bar, uint32_t &parity,
                                              uint32_t &head_hint, int tid, bool no_hint) {
  const int lane = tid & 31, warp = tid >> 5;
  const TopkUnit tu = topk_unit_decode(s, u);
  if (__builtin_expect(tu.split == 2, 0)) {
    // a doubled compact unit (indexer_batch_shape.cuh request_topk_doubled): two tokens one after
    // the other
    if (tid == 0) {
      const int pb = s.past[tu.request];
      topk_stage_rows(a.keys + size_t(s.key_prefix[tu.request]), size_t(m3batch::score_stride(pb)),
                      pb, tu.token - kTokensPerRequest * tu.request, 2, scratch, bar);
    }
    head_hint = topk_double_run(a, s, tu.request, tu.token, scratch, bar, parity, tid, no_hint);
    parity ^= 3u;
    // the unit's generic shared-memory stores (both tokens' select and publication words, in the
    // op scratch and the ring region) before the async proxy's later writes of the same bytes (a
    // later unit's row copies): every thread's proxy fence
    fence_proxy_async();
    return;
  }
  if (__builtin_expect(tu.split != 0, 0)) {
    // a paired small unit (indexer_batch_shape.cuh request_topk_paired): two tokens on the two warp
    // groups
    head_hint = topk_pair_run(a, s, tu.request, tu.token, scratch, tid, no_hint);
    // the unit's generic shared-memory stores (the groups' scratch blocks in the key
    // area) before the async proxy's later writes of the same bytes (a later compact unit's row
    // copy, behind the next claim's barriers): every thread's proxy fence
    fence_proxy_async();
    return;
  }
  const int b = tu.request, tok = tu.token, t = tok - kTokensPerRequest * b, past = s.past[b];
  const int C = token_blocks(past, t);
  int *ids_g = a.ids + size_t(tok) * kTopK;
  int *len_g = a.lengths + tok;
  const uint32_t *keys_t =
      a.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff); // the token's ids for the records
  // a compact unit's row copy ahead of the out-of-line select (run prestaged)
  if (tu.path == kPathCompact && tid == 0)
    topk_stage_rows(a.keys + size_t(s.key_prefix[b]), size_t(m3batch::score_stride(past)), past, t,
                    1, scratch, bar);
  // the publication's ACKs: the record lanes (warps 4..7, kRecTid0) read them now (relaxed, in
  // flight while the select runs) and complete the wait before the publication; the same lanes
  // store the records (topk_publish)
  const uint32_t ack = topk_rec_ack_read(a, tid - kRecTid0);
  // the paths' tests in the order compact (the out-of-line select's call), small (the
  // inline select), streaming, trivial: a compact unit, which the CTA's first TOPK unit at the
  // call's end runs cold, reaches its call without passing the inline small select's body
  if (tu.path == kPathCompact) {
    topk_select(keys_t, C, a.force_begin, a.force_end, scratch, bar, parity & 1u, true, tid, lane,
                warp);
    parity ^= 1u;
  } else if (tu.path == kPathSmall) {
    topk_select_small(keys_t, C, a.force_begin, a.force_end, scratch, tid, lane, warp);
  } else if (__builtin_expect(tu.path == kPathStreaming, 0)) {
    // the streaming select (out of line: one copy, which the dry pass topk_stream_dry has run on
    // the CTAs idle before their QKFIN items), behind an unlikely branch so that its call stays
    // off the compact and small paths' straight line
    topk_select_streaming(keys_t, a.group_max + size_t(tok) * size_t(a.sum_stride), C,
                          a.force_begin, a.force_end, scratch, tid, lane, warp, false);
  } else if (tu.path == kPathTrivial) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid] = tid < C ? tid : -1;
    if (tid == 0)
      *len_g = C;
    consumer_sync();
  }
  if (tu.path == kPathStreaming || tu.path == kPathCompact || tu.path == kPathSmall) {
    if (tid < kTopK)
      ids_g[tid] = ids[tid];
    if (tid == 0)
      *len_g = kTopK;
  }
  // no_hint: as topk_double_run
  // the hint's relaxed reads here (after the select); its all-claimed test behind the publication's
  // ranking (topk_publish's after_rank): see topk_double_run
  if (!no_hint && tid < 32)
    head_hint = topk_hint_read(a, s, tid);
  if (tid >= kRecTid0)
    topk_rec_wait_acks(a, tid - kRecTid0, ack);
  topk_publish(a, ids, m3batch::selection_count(past, t), C, tok, scratch, s.any_streaming != 0,
               tid, [&] {
                 if (!no_hint)
                   topk_exit_early(s, head_hint, tid);
               });
  topk_clear_rows(a, past, t, tok, tid);
  // the unit's generic shared-memory stores (the publication words at kPublishOff, the
  // streaming lists, the select's words) before the async proxy's later writes of the same bytes
  // (a later compact unit's row copy into the key area, issued by thread 0 behind the next claim's
  // barriers): every thread's proxy fence at the end of the unit
  fence_proxy_async();
}

// One thread per CTA, before the first unit: the CTA's TOPK mbarrier (parity 0 next).
__device__ __forceinline__ void topk_cta_init(uint64_t *bar) {
  mbar_init(smem_u32(bar), 1);
  mbar_fence_init();
}

// ---- paired small units (indexer_batch_shape.cuh request_topk_paired) -----------------------
// Group g = consumer warps 4 g .. 4 g + 3 (128 threads, named barrier 3 + g, free once the CTA's
// QKFIN table is done: its groups rejoin at a consumer barrier) runs token token + g of the unit.
// Each group has a scratch block of its own in the key area, which the small path does not use:
// publication words at 0 (the layout of kPublishOff), ids at kPairIdsOff, the four level
// histograms at kPairHistOff, the warp counts at kPairWcOff.
constexpr int kPairThreads = kConsumerThreads / 2;
constexpr int kPairWarps = kPairThreads / 32;
constexpr uint32_t kPairScratchBytes = 8u * 1024u;
constexpr uint32_t kPairIdsOff = 1024u, kPairHistOff = 2048u, kPairWcOff = 6144u;
static_assert(kPairThreads == kTopK && 2 * kPairThreads == kSmallMaxBlocks && kPairWarps == 4,
              "a group: one id and two keys per thread, the four id warps of the publication");
static_assert((kTopK + 8) * 4 + 132 * 2 <= kPairIdsOff && kPairIdsOff + kTopK * 4 <= kPairHistOff &&
                  kPairHistOff + 4 * 256 * 4 <= kPairWcOff &&
                  kPairWcOff + 16 * 4 <= kPairScratchBytes &&
                  2u * kPairScratchBytes <= kKeysOff + uint32_t(kMaxBlocks) * 4u &&
                  kPairHistOff % 16u == 0u,
              "the two groups' scratch blocks fit the key area");
static_assert(!token_counted(kSmallMaxBlocks) && !request_any_long(kSmallMaxBlocks * kBlockTokens),
              "SCORE writes no histogram or group-maximum row of a small token: nothing to clear");
__device__ __forceinline__ void pair_sync(int g) { named_sync(3 + g, kPairThreads); }

// One group (128 threads, tg = thread in the group, wl = warp in the group): the small select of
// one row of count <= 256 keys, two keys per thread (ids tg and tg + 128), with
// topk_select_small's arithmetic: the same level histograms, digit selections, early end and the
// same set and order of the ids (all of ids 0 .. 127 precede ids 128 .. 255 in id order); the ids
// land at gs + kPairIdsOff.
__device__ __forceinline__ void topk_select_small_pair(const uint32_t *__restrict__ keys_t,
                                                       int count, int fb, int fe, uint8_t *gs,
                                                       int tg, int lane, int wl, int g) {
  int *ids = reinterpret_cast<int *>(gs + kPairIdsOff);
  int *wc = reinterpret_cast<int *>(gs + kPairWcOff); // [sure r0, sure r1, eq r0, eq r1][4 warps]
  int *hist = reinterpret_cast<int *>(gs + kPairHistOff); // [4 levels][256 digits]
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const int i0 = tg, i1 = tg + kPairThreads;
  const bool in0 = i0 < count, in1 = i1 < count;
  const uint32_t key0 = in0 ? __ldcg(keys_t + i0) : 0u;
  const uint32_t key1 = in1 ? __ldcg(keys_t + i1) : 0u;
  const bool mem0 = in0 && radix_member(i0, fp), mem1 = in1 && radix_member(i1, fp);
  // the four level histograms start at zero; the previous readers of these words finished before
  // the claim's barrier
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    hist[256 * l + tg] = 0;
    hist[256 * l + tg + kPairThreads] = 0;
  }
  pair_sync(g);
  uint32_t prefix = 0u; // the bucket: members with key >> shift == prefix
  int shift = 0;
  int left = needed; // rank left inside the bucket
  bool ib0 = mem0, ib1 = mem1;
  if (needed > 0) {
#pragma unroll 1
    for (int l = 0; l < 4; ++l) {
      const int sh = 24 - 8 * l;
      int *h = hist + 256 * l;
      if (ib0)
        atomicAdd(h + int((key0 >> sh) & 255u), 1);
      if (ib1)
        atomicAdd(h + int((key1 >> sh) & 255u), 1);
      pair_sync(g);
      int d, rr, pop;
      small_digit_select(h, left, d, rr, pop, lane);
      prefix = (prefix << 8) | uint32_t(d);
      shift = sh;
      ib0 = ib0 && ((key0 >> sh) & 255u) == uint32_t(d);
      ib1 = ib1 && ((key1 >> sh) & 255u) == uint32_t(d);
      left = rr;
      if (rr == pop) // every member of the bucket is taken (the same value in every thread)
        break;
    }
  }
  const bool above0 = needed > 0 && mem0 && (key0 >> shift) > prefix;
  const bool above1 = needed > 0 && mem1 && (key1 >> shift) > prefix;
  const bool eq0 = needed > 0 && ib0, eq1 = needed > 0 && ib1;
  const bool sure0 = (in0 && !fp.select_forced && forced_id(i0, fp)) || above0;
  const bool sure1 = (in1 && !fp.select_forced && forced_id(i1, fp)) || above1;
  const unsigned lt = (1u << lane) - 1u;
  const unsigned ms0 = __ballot_sync(kFull, sure0), ms1 = __ballot_sync(kFull, sure1);
  const unsigned me0 = __ballot_sync(kFull, eq0), me1 = __ballot_sync(kFull, eq1);
  if (lane == 0) {
    wc[wl] = __popc(ms0);
    wc[kPairWarps + wl] = __popc(ms1);
    wc[2 * kPairWarps + wl] = __popc(me0);
    wc[3 * kPairWarps + wl] = __popc(me1);
  }
  pair_sync(g);
  // the sure / equal ids before each id in id order: ids 0 .. 127 (the first pass), then ids
  // 128 .. 255 (the second pass, behind all of the first)
  int s0 = __popc(ms0 & lt), e0 = __popc(me0 & lt);
  int s1 = __popc(ms1 & lt), e1 = __popc(me1 & lt);
#pragma unroll
  for (int w = 0; w < kPairWarps; ++w) {
    s0 += w < wl ? wc[w] : 0;
    e0 += w < wl ? wc[2 * kPairWarps + w] : 0;
    s1 += wc[w] + (w < wl ? wc[kPairWarps + w] : 0);
    e1 += wc[2 * kPairWarps + w] + (w < wl ? wc[3 * kPairWarps + w] : 0);
  }
  if (sure0 || (eq0 && e0 < left)) {
    const int pos = s0 + imin(e0, left);
    if (pos < kTopK)
      ids[pos] = i0;
  }
  if (sure1 || (eq1 && e1 < left)) {
    const int pos = s1 + imin(e1, left);
    if (pos < kTopK)
      ids[pos] = i1;
  }
  pair_sync(g);
}

// One group: topk_publish's records of one token (the same (owner, slot) ranks and words) on the
// group's 128 threads: the group's four warps hold the 128 ids, and lanes 0 .. 27 of each of the
// group's four warps, which acquired their ranks' ACKs (topk_wait_acks), store the records (at most
// two per lane).
template <class AfterRank = NoAfterRank>
__device__ __forceinline__ void
topk_publish_pair(const TopkArgs &a, const int *ids, int count, int blocks, int tok, uint8_t *gs,
                  int tg, int lane, int wl, int g, AfterRank &&after_rank = AfterRank{}) {
  auto *keys = reinterpret_cast<uint32_t *>(gs);
  auto *counts = keys + kTopK;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  const int id = tg < count ? ids[tg] : -1;
  static_assert(m3ia::kWorld == 8 && kTopK == 4 * 32, "eight owners; four warps of ids");
  int *wcnt = reinterpret_cast<int *>(keys); // [4 warps][8 owners]
  const int own = id >= 0 ? m3ia::arena::sel_owner(id) : m3ia::kWorld;
  const unsigned peers = __match_any_sync(kFull, own);
  const int within = __popc(peers & ((1u << lane) - 1u));
  unsigned mine = 0u;
#pragma unroll
  for (int o = 0; o < m3ia::kWorld; ++o) {
    const unsigned m = __ballot_sync(kFull, own == o);
    if (lane == o)
      mine = m;
  }
  if (lane < m3ia::kWorld)
    wcnt[wl * m3ia::kWorld + lane] = __popc(mine);
  slots[tg] = 0;
  if (tg < 132 - kTopK)
    slots[kTopK + tg] = 0;
  pair_sync(g);
  if (tg < m3ia::kWorld) {
    int c = 0;
#pragma unroll
    for (int w = 0; w < kPairWarps; ++w)
      c += wcnt[w * m3ia::kWorld + tg];
    counts[tg] = uint32_t(c);
  }
  {
    const int v = wcnt[lane], lo = lane & 7, lw = lane >> 3;
    int tot = v + __shfl_xor_sync(kFull, v, 8); // owner lo's ids over the four warps
    tot += __shfl_xor_sync(kFull, tot, 16);
    int incl = tot; // inclusive scan over the owners (segments of eight lanes)
#pragma unroll
    for (int d = 1; d < m3ia::kWorld; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incl, d, m3ia::kWorld);
      incl += lo >= d ? t : 0;
    }
    int incw = v; // inclusive scan over the warps (lane stride 8)
#pragma unroll
    for (int d = 1; d < kPairWarps; d <<= 1) {
      const int t = __shfl_up_sync(kFull, incw, m3ia::kWorld * d);
      incw += lw >= d ? t : 0;
    }
    const int base = __shfl_sync(kFull, (incl - tot) + (incw - v),
                                 wl * m3ia::kWorld + (own < m3ia::kWorld ? own : 0));
    if (id >= 0)
      slots[within + base] = uint16_t(m3ia::arena::sel_slot(id));
  }
  pair_sync(g);
  after_rank();
  // lane l < 28 of group warp wl stores records k and k + 16 (k = 4 wl + l / 7) of rank
  // ack_peer(l), whose ACK it acquired (topk_wait_acks): every record of every rank exactly once
  static_assert(kPairWarps * kAckLanesPerPeer == 16 && m3ia::arena::kSelRecPerTok <= 32 &&
                    m3ia::arena::kSelRecPerTok > 16,
                "sixteen record lanes per rank, at most two records each");
  if (lane < kAckLanes) {
    const int peer = ack_peer(lane);
    uint8_t *dst = a.sel[peer] + size_t(tok) * m3ia::arena::kSelRecPerTok * 16;
#pragma unroll 1
    for (int r = wl * kAckLanesPerPeer + lane / (m3ia::kWorld - 1); r < m3ia::arena::kSelRecPerTok;
         r += kPairWarps * kAckLanesPerPeer) {
      uint32_t w0, w1, w2;
      if (r == 0) {
        w0 = counts[0] | (counts[1] << 8) | (counts[2] << 16) | (counts[3] << 24);
        w1 = counts[4] | (counts[5] << 8) | (counts[6] << 16) | (counts[7] << 24);
        w2 = m3ia::arena::sel_head_word2(count, blocks);
      } else {
        const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (r - 1));
        w0 = words[0];
        w1 = words[1];
        w2 = words[2];
      }
      st_rec(dst + size_t(r) * 16, w0, w1, w2, a.pub);
    }
  }
}

// All 256 consumer threads: paired small unit tu (tokens tu.token and tu.token + 1 of request
// tu.request, both on the small path): group g selects, stores and publishes token tu.token + g;
// the groups rejoin at a consumer barrier (the group scratch is rewritten only behind it).
__device__ __noinline__ uint32_t topk_pair_run(const TopkArgs &a, const BatchShape &s, int b,
                                               int tok0, uint8_t *scratch, int tid, bool no_hint) {
  const int lane = tid & 31, warp = tid >> 5, g = warp / kPairWarps, wl = warp % kPairWarps;
  const int tg = tid % kPairThreads;
  const int tok = tok0 + g, t = tok - kTokensPerRequest * b, past = s.past[b];
  const int C = token_blocks(past, t);
  uint8_t *gs = scratch + kKeysOff + uint32_t(g) * kPairScratchBytes;
  // the publication's ACKs: lanes 0 .. 27 of every warp of the group read them now (relaxed, in
  // flight while the select runs) and complete the wait before the publication (the group's four
  // warps store the records, at most two per lane)
  const uint32_t ack = topk_ack_read(a, lane);
  const uint32_t *keys_t =
      a.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
  topk_select_small_pair(keys_t, C, a.force_begin, a.force_end, gs, tg, lane, wl, g);
  const int *ids = reinterpret_cast<const int *>(gs + kPairIdsOff);
  a.ids[size_t(tok) * kTopK + tg] = ids[tg];
  if (tg == 0)
    a.lengths[tok] = kTopK;
  // no_hint: as topk_double_run
  // the hint's relaxed reads here (after the select); its all-claimed test behind the group's
  // ranking (topk_publish_pair's after_rank): see topk_double_run
  const uint32_t hint = no_hint ? 0u : topk_hint_read(a, s, tid);
  topk_wait_acks(a, lane, ack);
  topk_publish_pair(a, ids, m3batch::selection_count(past, t), C, tok, gs, tg, lane, wl, g, [&] {
    if (!no_hint)
      topk_exit_early(s, hint, tid);
  });
  consumer_sync();
  return hint;
}

} // namespace topk
} // namespace m3idxb
