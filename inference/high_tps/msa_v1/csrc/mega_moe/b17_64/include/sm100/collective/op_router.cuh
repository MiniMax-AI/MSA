#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b17_64::kernels {
// Router partials travel as single-copy-atomic 64-bit records {FP32 bits,
// generation} indexed [split][token][expert].
__device__ __forceinline__ uint64_t *router_records(Args const &a) {
  return reinterpret_cast<uint64_t *>(arena(a) + kRouterRecords);
}
__device__ __forceinline__ void router_record_store(uint64_t *p, uint32_t bits, uint32_t gen) {
  uint64_t const record = uint64_t(bits) | (uint64_t(gen) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0],%1;" ::"l"(p), "l"(record) : "memory");
}
__device__ __forceinline__ uint64_t router_record_load(uint64_t const *p) {
  uint64_t record;
  asm volatile("ld.relaxed.gpu.global.b64 %0,[%1];" : "=l"(record) : "l"(p) : "memory");
  return record;
}

// Router job j (routed CTA kRouterBase + j): experts 16*(j/12)..+15 over the
// K512 split j%12, for every chunk of eight tokens this rank routes of its
// group. Consumer warps 0-3 request the two 16 KiB weight pages once
// (router_weights); all four producer warps store each chunk's BF16 token
// codes (16 bytes per K) in its own buffer, which the consumer warps expand
// into exact FP32 operand pairs and reduce in a fixed FP32 order: sequential
// K per lane, the kq pair tree within a warp, then warp order. The first
// kRouterPreload chunks are loaded before the CTA's entry barrier, the later
// ones (at most four more) right after (never waiting for a pass); a pass
// reduces up to kRouterPass4 chunks (each accumulator keeps its own sequence,
// so the pass split changes no logit).
constexpr int kRouterPartialChunk = 8 * 128; // floats: [warp][expert][token]
// Thread 0 arms the weight barrier right after its initialization; requester
// l (0..15: lane l % 4 of consumer warp l / 4) then requests row l (both
// pages' K512, one 2 KiB copy; the request issue is spread over four warps:
// nothing else precedes these rows).
__device__ inline void router_weights_arm() {
  expect_bytes(bar(kBarRouterPage), 16 * 2 * kRouterK * 4);
}
__device__ inline void router_weights(Args const &a, int job, int row) {
  uint8_t *const smem = dynamic_smem();
  int const tile = job / kRouterSplits, split = job % kRouterSplits;
  int const k0 = split * (H / kRouterSplits);
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0],[%1],%2,[%3],%4;" ::"r"(smem_address(smem + kRing + row * kRouterRowStride * 4)),
      "l"(a.router_weight + size_t(tile * 16 + row) * H + k0), "r"(2 * kRouterK * 4),
      "r"(bar(kBarRouterPage)), "l"(evict_first_policy())
      : "memory");
}
// The BF16 words of one chunk: producer thread ptid owns the four adjacent
// K kk0..kk0+3 of page ptid / 64 (kk0 = 4 (ptid % 64)), one 64-bit word of
// each of the chunk's eight token rows.
struct RouterWords {
  uint2 v[kChunk];
};
__device__ __forceinline__ void router_load_chunk(Args const &a, int job, int ptid, int chunk,
                                                  RouterWords &x) {
  // Only this group's tokens are routed here, straight from the caller rows.
  int const stage = ptid / 64, kk0 = 4 * (ptid % 64);
  uint16_t const *rows = a.post_attention_norm + size_t(chunk * kChunk) * H +
                         (job % kRouterSplits) * (H / kRouterSplits) + stage * kRouterK + kk0;
#pragma unroll
  for (int t = 0; t < kChunk; ++t)
    x.v[t] = load_cs_v2(rows + size_t(t) * H);
}
// The chunk's BF16 codes of K kk, token pairs (t0,t1),(t2,t3),(t4,t5),(t6,t7),
// are stored as one 16-byte word; then the buffer is published. The consumers
// expand them (exactly) into FP32 operand pairs: half the shared-memory bytes
// of storing the expanded pairs, the router's critical resource.
__device__ __forceinline__ void router_store_chunk(int ptid, int chunk, RouterWords const &x) {
  uint8_t *const smem = dynamic_smem();
  int const stage = ptid / 64, kk0 = 4 * (ptid % 64);
  uint8_t *const xs = smem + kRouterX + chunk * kRouterXStride + stage * kRouterK * 16;
  // K kk0 + q: the low (q even) or high (q odd) BF16 of word q / 2 of every
  // token row, two tokens per 32-bit word.
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint32_t const sel = (q & 1) ? 0x7632u : 0x5410u;
    uint32_t w[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      uint32_t const lo = (q < 2) ? x.v[2 * p].x : x.v[2 * p].y;
      uint32_t const hi = (q < 2) ? x.v[2 * p + 1].x : x.v[2 * p + 1].y;
      w[p] = __byte_perm(lo, hi, sel);
    }
    *reinterpret_cast<uint4 *>(xs + (kk0 + q) * 16) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  // The token buffers are overwritten by the CTA's first FC1 pages (async
  // proxy) once the router has retired.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if ((ptid & 31) == 0)
    arrive_bar(bar(kBarXFull + chunk * 8));
}
// Router split: a group of at least kRouterSplitChunks token chunks is routed
// by its four ranks together, rank q of the group taking the group's chunks
// q, q + 4, ... (every rank holds the full router weight; each token's routes
// are computed by exactly one rank of its group, with the same instruction
// sequence, and pushed to all eight ranks). A smaller group is routed by each
// of its ranks, as one unit, and pushed to the peer rank of the other group.
constexpr int kRouterSplitChunks = 2;
__device__ __forceinline__ int group_chunks(Args const &a) {
  int const own = own_group(a);
  return (group_end(a, own) - group_begin(a, own)) / kChunk;
}
__device__ __forceinline__ bool router_split(Args const &a) {
  return group_chunks(a) >= kRouterSplitChunks;
}
// This rank's c-th router chunk (a chunk index within its group).
__device__ __forceinline__ int router_chunk(Args const &a, int c) {
  return router_split(a) ? (a.rank & (GROUP_RANKS - 1)) + GROUP_RANKS * c : c;
}
// The number of chunks this rank routes (none for the ranks q >= chunks of a
// group of fewer than four chunks).
__device__ __forceinline__ int router_chunks(Args const &a) {
  int const all = group_chunks(a);
  if (!router_split(a))
    return all;
  int const q = a.rank & (GROUP_RANKS - 1);
  return (all - q + GROUP_RANKS - 1) / GROUP_RANKS;
}
// Whether this rank routes its group's token i (index within the group).
__device__ __forceinline__ bool routes_token(Args const &a, int i) {
  return !router_split(a) || (i / kChunk) % GROUP_RANKS == (a.rank & (GROUP_RANKS - 1));
}
// Called before the entry barrier: the words of the first four chunks this
// rank routes, a whole first pass (a rank routes at most kRouterBuffers
// chunks; the others are loaded after the barrier, two pairs ahead of the
// stores).
constexpr int kRouterPreload = 2 * kRouterPassChunks;
// The loads are unconditional (a chunk beyond the group reloads its last
// chunk, never stored), so all of them are in flight at once: one round trip
// instead of one per chunk.
__device__ inline void router_preload(Args const &a, int job, int ptid,
                                      RouterWords (&x)[kRouterPreload]) {
  int const chunks = router_chunks(a);
#pragma unroll
  for (int c = 0; c < kRouterPreload; ++c)
    router_load_chunk(a, job, ptid, chunks > 0 ? router_chunk(a, min(c, chunks - 1)) : 0, x[c]);
}
// The rank's chunks in pairs, in one rolled loop (one copy of the pair's
// loads and stores in the once-per-call instruction stream): each pass of the
// loop requests the pair two ahead before it stores the current one, so the
// pairs after the preloaded ones cost one round trip together.
__device__ inline void router_produce(Args const &a, int job, int ptid,
                                      RouterWords const (&x)[kRouterPreload]) {
  int const chunks = router_chunks(a);
  RouterWords y[2] = {x[0], x[1]}, w[2] = {x[2], x[3]};
#pragma unroll 1
  for (int c0 = 0; c0 < chunks; c0 += 2) {
    RouterWords z[2];
    if (c0 + 4 < chunks)
#pragma unroll
      for (int c = 0; c < 2; ++c)
        router_load_chunk(a, job, ptid, router_chunk(a, min(c0 + 4 + c, chunks - 1)), z[c]);
#pragma unroll
    for (int c = 0; c < 2; ++c)
      if (c0 + c < chunks)
        router_store_chunk(ptid, c0 + c, y[c]);
    y[0] = w[0];
    y[1] = w[1];
    w[0] = z[0];
    w[1] = z[1];
  }
}

// One reduction pass over NC (one to four) consecutive chunks chunk0.. (each
// logit runs exactly the single-chunk instruction sequence: per lane K
// kbase + kq + 4j for j = 0..15 in order, the kq pair tree, then warp order).
// Lane eighth c = lane / 8 reduces chunk chunk0 + c (lanes of a missing chunk
// run chunk0 again and store nothing), lane pair half eh = (lane / 4) % 2 the
// experts 2m + eh (m < 8; with the 8-mod-32 row stride kRouterRowStride the
// two halves' words sit in distinct banks): per K a warp reads eight weight
// words and each lane its chunk's eight tokens once (twelve shared-memory
// wavefronts per K and warp for four chunks, the pass's limiting resource).
// One copy of the pass for every count (once-per-call code is fetched cold).
__device__ __forceinline__ void router_pass(Args const &a, int job, int tid, uint32_t generation,
                                            int first, int chunk0, int NC) {
  uint8_t *const smem = dynamic_smem();
  int const warp = tid / 32, lane = tid & 31, c = lane >> 3, eh = (lane >> 2) & 1, kq = lane & 3;
  int const stage = warp / 4, kbase = (warp & 3) * 64;
  float const *const wp = reinterpret_cast<float const *>(smem + kRing) + eh * kRouterRowStride +
                          stage * kRouterK + kbase + kq;
  float *const partials = reinterpret_cast<float *>(smem + kRouterPartials);
#pragma unroll 1
  for (int i = 0; i < NC; ++i)
    wait_bar(bar(kBarXFull + (chunk0 + i) * 8), 0);
  int const mine = c < NC ? c : 0;
  uint8_t const *const xp = smem + kRouterX + (chunk0 + mine) * kRouterXStride +
                            stage * kRouterK * 16 + (kbase + kq) * 16;
  // acc[m][p]: expert 2m + eh, token pair (2p, 2p+1).
  uint64_t acc[8][4] = {};
#pragma unroll 2
  for (int j = 0; j < 16; ++j) {
    // The exact FP32 values of the BF16 pairs: (t0,t1),(t2,t3),(t4,t5),(t6,t7).
    // The low code moves up by a byte permute (ALU pipe), not a shift the
    // compiler lowers to an integer multiply on the FMA pipe the FFMA2s use.
    uint4 const v = *reinterpret_cast<uint4 const *>(xp + j * 64);
    uint64_t const xv[4] = {
        uint64_t(__byte_perm(v.x, 0u, 0x1044u)) | (uint64_t(v.x & 0xffff0000u) << 32),
        uint64_t(__byte_perm(v.y, 0u, 0x1044u)) | (uint64_t(v.y & 0xffff0000u) << 32),
        uint64_t(__byte_perm(v.z, 0u, 0x1044u)) | (uint64_t(v.z & 0xffff0000u) << 32),
        uint64_t(__byte_perm(v.w, 0u, 0x1044u)) | (uint64_t(v.w & 0xffff0000u) << 32)};
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      uint32_t const b = __float_as_uint(wp[2 * m * kRouterRowStride + 4 * j]);
      uint64_t const wm = uint64_t(b) | (uint64_t(b) << 32);
#pragma unroll
      for (int p = 0; p < 4; ++p)
        asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(acc[m][p]) : "l"(wm), "l"(xv[p]));
    }
  }
  // The kq pair tree (p0 + p1) + (p2 + p3) as a transposing exchange: each
  // level sends only the half of the sums the lane does not keep, so lane kq
  // ends with the sums of experts 2 (m' + 4 (kq & 1)) + eh (m' < 4), tokens
  // 4 (kq >> 1)..+3. An operand pair may arrive swapped, which IEEE addition
  // does not see.
  auto exchange = [](uint64_t send, uint64_t keep, int distance) {
    uint32_t const lo = __shfl_xor_sync(0xffffffffu, uint32_t(send), distance);
    uint32_t const hi = __shfl_xor_sync(0xffffffffu, uint32_t(send >> 32), distance);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(keep) : "l"(uint64_t(lo) | (uint64_t(hi) << 32)));
    return keep;
  };
  bool const odd = (kq & 1) != 0, high = (kq & 2) != 0;
  uint64_t pair[4][4], quad[4][2];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int p = 0; p < 4; ++p)
      pair[m][p] = exchange(odd ? acc[m][p] : acc[m + 4][p], odd ? acc[m + 4][p] : acc[m][p], 1);
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int p = 0; p < 2; ++p)
      quad[m][p] =
          exchange(high ? pair[m][p] : pair[m][p + 2], high ? pair[m][p + 2] : pair[m][p], 2);
  if (c < NC)
#pragma unroll
    for (int m = 0; m < 4; ++m)
      *reinterpret_cast<uint4 *>(partials + c * kRouterPartialChunk + warp * 128 +
                                 (2 * (m + 4 * (kq & 1)) + eh) * 8 + 4 * (kq >> 1)) =
          make_uint4(uint32_t(quad[m][0]), uint32_t(quad[m][0] >> 32), uint32_t(quad[m][1]),
                     uint32_t(quad[m][1] >> 32));
  consumer_sync();
#pragma unroll 1
  for (int index = tid; index < 128 * NC; index += kConsumers) {
    int const ci = index / 128, e = (index & 127) / 8, t = index & 7;
    float const *const part = partials + ci * kRouterPartialChunk;
    float logit = part[e * 8 + t];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      logit += part[w * 128 + e * 8 + t];
    router_record_store(router_records(a) +
                            (size_t(job % kRouterSplits) * kMaxTokens + first +
                             router_chunk(a, chunk0 + ci) * kChunk + t) *
                                E +
                            (job / kRouterSplits) * 16 + e,
                        __float_as_uint(logit), generation);
  }
  consumer_sync();
}

__device__ inline void router_consume(Args const &a, int job, int tid, uint32_t generation) {
  int const first = group_begin(a, own_group(a));
  // The chunks this rank routes (its share of the group's under the split).
  int const chunks = router_chunks(a);
  wait_bar(bar(kBarRouterPage), 0);
  // This CTA's router weights have landed. The jobs of the last expert tile
  // (the last router CTAs to start) release the shared CTAs' L2 prefetch,
  // which then streams while the router passes compute (no latency-critical
  // memory traffic) instead of during the route selection and hand-off.
  // Timing only: it orders no data, so the store is relaxed.
  if (tid == 0 && job >= kRouterJobs - kRouterSplits)
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(
                     flag(a, kRouterLanded, job - (kRouterJobs - kRouterSplits))),
                 "r"(generation)
                 : "memory");
    // Passes of up to kRouterPass4 of this rank's chunks (none on a rank of a
    // split group with fewer chunks than ranks).
#pragma unroll 1
  for (int c0 = 0; c0 < chunks; c0 += kRouterPass4) {
    router_pass(a, job, tid, generation, first, c0, min(kRouterPass4, chunks - c0));
    // The pass's records are stored (router_pass ends at a consumer barrier):
    // timing only, the records carry their own readiness.
    if (tid == 0)
      *reinterpret_cast<int volatile *>(smem_at<int>(kRouterPassesDone)) = c0 / kRouterPass4 + 1;
  }
  // Every consumer has finished reading the router pages, token buffers and
  // partials, which the first FC1 pages of this CTA (async proxy) overlay:
  // each consumer orders its generic accesses before them, then the retired
  // barrier publishes it.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    arrive_bar(bar(kBarRouterRetired));
}

// Order-equivalent total-order key: higher score -> larger key, -0 == +0,
// NaN -> 0 so a NaN candidate is never adopted across lanes.
__device__ inline uint32_t score_key(float s) {
  s = (s == 0.f) ? 0.f : s;
  uint32_t b = __float_as_uint(s);
  b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return s == s ? b : 0u;
}
__device__ __forceinline__ void order_candidate(uint32_t &ka, int &ia, float &ra, uint32_t &kb,
                                                int &ib, float &rb) {
  if (kb > ka || (kb == ka && ib < ia)) {
    uint32_t kt = ka;
    ka = kb;
    kb = kt;
    int it = ia;
    ia = ib;
    ib = it;
    float rt = ra;
    ra = rb;
    rb = rt;
  }
}
// One warp's top-4 selection over 128 experts (four per lane) with fixed
// tie (lowest expert id first), NaN and normalization rules.
__device__ inline void select_top4(float const (&raw)[4], float const (&score)[4], int lane,
                                   int (&ids)[K], float (&weights)[K]) {
  float denominator = 0.f;
  bool any_nan = false;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    any_nan |= score[i] != score[i];
  any_nan = __any_sync(0xffffffffu, any_nan);
  if (!any_nan) {
    uint32_t key[4];
    int candidate[4];
    float candidate_raw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      key[i] = score_key(score[i]);
      candidate[i] = lane + i * 32;
      candidate_raw[i] = raw[i];
    }
    order_candidate(key[0], candidate[0], candidate_raw[0], key[1], candidate[1], candidate_raw[1]);
    order_candidate(key[2], candidate[2], candidate_raw[2], key[3], candidate[3], candidate_raw[3]);
    order_candidate(key[0], candidate[0], candidate_raw[0], key[2], candidate[2], candidate_raw[2]);
    order_candidate(key[1], candidate[1], candidate_raw[1], key[3], candidate[3], candidate_raw[3]);
    order_candidate(key[1], candidate[1], candidate_raw[1], key[2], candidate[2], candidate_raw[2]);
    // The four selections run in a rolled loop (once-per-call code is fetched
    // cold); each one's id and weight go to their slot by predicate.
#pragma unroll 1
    for (int selected = 0; selected < K; ++selected) {
      uint32_t local_key = key[0];
      int winner = candidate[0];
      uint32_t kmax = __reduce_max_sync(0xffffffffu, local_key);
      winner = __reduce_min_sync(0xffffffffu, local_key == kmax ? winner : E);
      float weight = winner == candidate[0] ? candidate_raw[0] : 0.f;
      weight = __shfl_sync(0xffffffffu, weight, winner & 31);
      if (winner == candidate[0]) {
        key[0] = key[1];
        key[1] = key[2];
        key[2] = key[3];
        candidate[0] = candidate[1];
        candidate[1] = candidate[2];
        candidate[2] = candidate[3];
        candidate_raw[0] = candidate_raw[1];
        candidate_raw[1] = candidate_raw[2];
        candidate_raw[2] = candidate_raw[3];
      }
#pragma unroll
      for (int q = 0; q < K; ++q)
        if (q == selected) {
          ids[q] = winner;
          weights[q] = weight;
        }
      denominator += weight;
    }
  } else {
    bool used[4] = {};
#pragma unroll 1
    for (int selected = 0; selected < K; ++selected) {
      int winner = -1;
      float best = -__int_as_float(0x7f800000);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int e = lane + i * 32;
        if (!used[i] && (winner < 0 || score[i] > best || (score[i] == best && e < winner))) {
          best = score[i];
          winner = e;
        }
      }
      if (!__any_sync(0xffffffffu, best != best)) {
        uint32_t key = score_key(best);
        uint32_t kmax = __reduce_max_sync(0xffffffffu, key);
        winner = __reduce_min_sync(0xffffffffu, key == kmax ? winner : E);
      } else {
#pragma unroll
        for (int distance = 16; distance; distance >>= 1) {
          float other = __shfl_xor_sync(0xffffffffu, best, distance);
          int e = __shfl_xor_sync(0xffffffffu, winner, distance);
          if (e >= 0 && (winner < 0 || other > best || (other == best && e < winner))) {
            best = other;
            winner = e;
          }
        }
      }
      float weight = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (lane + i * 32 == winner) {
          used[i] = true;
          weight = raw[i];
        }
      weight = __shfl_sync(0xffffffffu, weight, winner & 31);
#pragma unroll
      for (int q = 0; q < K; ++q)
        if (q == selected) {
          ids[q] = winner;
          weights[q] = weight;
        }
      denominator += weight;
    }
  }
  if (!(denominator > 0.f))
    denominator = 1.f;
#pragma unroll
  for (int i = 0; i < K; ++i)
    weights[i] = weights[i] / denominator;
}

// Route record of call token t, parity double buffered by the call
// generation, in the arena of `receiver`: one single-copy-atomic 16-byte
// record {four packed expert ids, BF16 weights 0|1, BF16 weights 2|3,
// generation}. The combine uses every route weight rounded to BF16 (RN), its
// only use, so the record carries exactly the values it uses.
// The records lie 16 bytes apart (eight tokens per 128-byte line): the
// adoption polls of a warp's 32 consecutive tokens take four line requests,
// not 32 (every CTA polls every token's record, so a line's poll count is the
// same either way).
__device__ __forceinline__ uint8_t *route_record(Args const &a, int receiver, uint32_t parity,
                                                 int t) {
  return a.arena[receiver] + kRouteLines + size_t(parity) * kRouteLineParity + size_t(t) * 16;
}
// Round-to-nearest-even FP32 -> BF16 pair {lo, hi} in one hardware conversion.
__device__ __forceinline__ uint32_t route_weights_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Route selection of this group's call token t = group begin + role (only
// roles below the group's token count select one). Each producer thread
// reduces one expert's twelve split partials in split order. The records go
// to every rank under the router split, otherwise to this rank and to the
// peer rank of the other group.
__device__ inline void select_routes(Args const &a, int role, int ptid, float bias,
                                     uint32_t generation) {
  float *const raw_s = smem_at<float>(kSelectScratch);
  float *const score_s = raw_s + E;
  int const t = group_begin(a, own_group(a)) + role, lane = ptid & 31, e = ptid;
  uint64_t const *records = router_records(a) + size_t(t) * E + e;
  float part[kRouterSplits];
  uint32_t pending = (1u << kRouterSplits) - 1u;
  for (int spins = 0; pending; ++spins) {
    uint64_t value[kRouterSplits];
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      if (pending & (1u << split))
        value[split] = router_record_load(records + size_t(split) * kMaxTokens * E);
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      if ((pending & (1u << split)) && uint32_t(value[split] >> 32) == generation) {
        part[split] = __uint_as_float(uint32_t(value[split]));
        pending &= ~(1u << split);
      }
    if (pending && spins > 2)
      __nanosleep(64);
  }
  float logit = 0.f;
#pragma unroll
  for (int split = 0; split < kRouterSplits; ++split)
    logit += part[split];
  float p = 1.f / (1.f + __expf(-logit));
  p = p == p ? p : 0.f;
  raw_s[e] = p;
  score_s[e] = p + bias;
  producer_sync();
  if (ptid < 32) {
    float raw[4], score[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      raw[i] = raw_s[lane + i * 32];
      score[i] = score_s[lane + i * 32];
    }
    int ids[K];
    float weights[K];
    select_top4(raw, score, lane, ids, weights);
    // The selection is warp-uniform: lane r < WORLD stores the copy of rank
    // a.rank ^ r (lane 0 this rank's own, GPU scope; the copies crossing
    // NVLink at system scope), all at once rather than one lane storing them
    // in turn. With the router split every other rank needs the record,
    // without it only the peer rank of the other group.
    uint32_t const packed = uint32_t(ids[0]) | (uint32_t(ids[1]) << 8) | (uint32_t(ids[2]) << 16) |
                            (uint32_t(ids[3]) << 24);
    uint32_t const w01 = route_weights_bf16x2(weights[0], weights[1]);
    uint32_t const w23 = route_weights_bf16x2(weights[2], weights[3]);
    uint32_t const parity = generation & 1u;
    if (lane == 0)
      record_store(route_record(a, a.rank, parity, t), packed, w01, w23, generation);
    else if (lane < WORLD && (router_split(a) || lane == GROUP_RANKS))
      record_store_sys(route_record(a, a.rank ^ lane, parity, t), packed, w01, w23, generation);
  }
  // Group construction reuses the selection scratch.
  producer_sync();
}

// Adopt call token t's route record (x: its four packed expert ids) into the
// CTA's tables. The whole record is stored: every word of the flag-in-data
// load is used, so it stays one single-copy-atomic 16-byte access.
__device__ __forceinline__ void adopt_record(int t, uint4 const &record) {
  auto records_s = smem_at<uint4>(kRouteIds);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  records_s[t] = record;
  uint32_t const ids = record.x;
  // Expert e's token mask: 64-bit words E w + e (tokens 64w..64w+63),
  // set through their 32-bit halves (native shared atomics; a 64-bit OR is a
  // compare-and-swap loop that serializes the tokens of a hot expert).
  unsigned *const halves = reinterpret_cast<unsigned *>(masks);
#pragma unroll
  for (int k = 0; k < K; ++k)
    atomicOr(halves + 2 * (E * (t >> 6) + ((ids >> (8 * k)) & 255u)) + ((t >> 5) & 1),
             1u << (t & 31));
}

// The route slot placement of group construction (below): the four epilogue
// warps (x = tid), right after they have built the group tables (build_tables;
// the producer warps go on to stage 2 at the route adoption).
// Every route takes its slot directly (not one expert's routes in a serial
// chain per thread): an expert's routes are ordered this group's tokens
// first, then the other group's, each in token order, so route (t, k) is
// number n = the expert's routes from tokens ordered before t: the prefix
// count of the earlier words plus the routes of t's own word below t (one
// mask word per route). Four routes per round (routes r0 + kPlacers q):
// branch-free (a route beyond the call reads route r0's tables and stores
// nothing), so their table reads are all in flight together; then their
// slots are stored. Each thread then orders its reads of the masks and route
// ids (ring slot 2) before the producer's first pages overwrite them through
// the async proxy.
constexpr int kPlacers = 128;
__device__ inline void place_routes(Args const &a, int x) {
  int const tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  auto records_s = smem_at<uint4>(kRouteIds);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_routes = smem_at<uint16_t>(kGroupRoutes);
  auto group_first = smem_at<uint16_t>(kGroupFirst);
  auto prefix = smem_at<uint32_t>(kMaskPrefix);
  auto counts = smem_at<uint32_t>(kExpertCounts);
  auto expert_group0 = smem_at<uint16_t>(kExpertGroup0);
  auto expert_groupn = smem_at<uint16_t>(kExpertGroupN);
  // This group's tokens of each mask word (written by build_groups).
  auto own_words = smem_at<unsigned long long>(kOwnWords);
  constexpr int kSlotBatch = 4;
  int const routes = tokens * K;
#pragma unroll 1
  for (int r0 = x; r0 < routes; r0 += kSlotBatch * kPlacers) {
    int slot[kSlotBatch];
#pragma unroll
    for (int q = 0; q < kSlotBatch; ++q) {
      int const r = r0 + q * kPlacers < routes ? r0 + q * kPlacers : r0;
      int const t = r / K, k = r % K, v = t >> 6;
      int const ex = int((records_s[t].x >> (8 * k)) & 255u);
      bool const own_t = t >= first && t < last;
      unsigned long long const m = masks[E * v + ex], b = (1ull << (t & 63)) - 1ull;
      unsigned long long const ow = own_words[v];
      uint32_t const pre = prefix[E * v + ex], cnt = counts[ex];
      int const g0 = int(expert_group0[ex]), gn = int(expert_groupn[ex]);
      int const own_n = int(pre & 0xffffu) + __popcll(m & ow & b);
      int const other_n = int(cnt & 0xffffu) + int(pre >> 16) + __popcll(m & ~ow & b);
      int const n = own_t ? own_n : other_n;
      int const all_n = int(cnt >> 16);
      // Split width 8, 16 or 32 (width_bucket) as a shift.
      int const shift = all_n <= kChunk ? 3 : all_n <= kWideN ? 4 : 5;
      static_assert(kChunk == 8 && kWideN == 16 && kMaxWidth == 32);
      int const split = n >> shift;
      int const g = split == 0 ? g0 : gn + split;
      slot[q] = int(group_first[g]) + (n & ((1 << shift) - 1));
    }
#pragma unroll
    for (int q = 0; q < kSlotBatch; ++q)
      if (r0 + q * kPlacers < routes)
        group_routes[slot[q]] = uint16_t(r0 + q * kPlacers);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
// Every routed CTA adopts all route records and builds the same groups
// (identical within a rank; ranks number their groups independently). A
// token selects distinct experts, so one token mask per expert determines
// every group. Each expert's routes are ordered with this rank's
// group's tokens first (in token order), then the other group's, and split
// into groups of its split width (width_bucket of its route count: one N8
// group for at most eight routes, one N16 group for at most sixteen, else
// groups of at most 32); a group's MMA width is the bucket of its own size.
// Numbering, in three regions:
//   1. groups 0..n_cold-1: the first groups of the experts this rank's group
//      selected at most kChunk times (cold), experts ascending;
//   2. every group of each expert this rank's group selected more than
//      kChunk times (hot: at least N16 from this group's routes alone),
//      experts ascending, an expert's split groups adjacent: their FC1 and
//      FC2 tickets are adjacent too, so the passes over one expert's weights
//      run at the same time on different CTAs and share them in L2 instead
//      of streaming them from HBM again;
//   3. the remaining groups (further groups of the cold experts, and the
//      experts only the other group selected), experts ascending.
// Region 1 depends only on this group's routes: it is published
// (kBarGroupsOwn) as soon as they are adopted, while the other group's
// records still cross from the other group's ranks. Producer warps run
// this (the adoption and region 1); producer thread 0 publishes region 1
// and then the adoption (kBarAdopted), after which the epilogue warps build
// the remaining tables (build_tables). Consumer warp 7 requests the CTA's
// early weight pages on kBarGroupsOwn.
__device__ inline void build_groups(Args const &a, int ptid, uint32_t generation) {
  int const tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_expert = smem_at<uint8_t>(kGroupExpert);
  auto adopted = smem_at<int>(kOwnAdopted);
  // Only the call's words (tokens + 63) / 64 are set and read below. The
  // once-per-call loops over mask words stay rolled (fetched cold).
#pragma unroll 1
  for (int w = 0; w < (tokens + 63) / 64; ++w)
    masks[E * w + ptid] = 0ull;
  if (ptid == 0)
    *adopted = 0;
  // This group's tokens [first, last) of mask word w (thread w), read by the
  // loops below: one copy of the 64-bit bound arithmetic.
  auto own_words = smem_at<unsigned long long>(kOwnWords);
  if (ptid < kMaskWords) {
    auto below = [](int n, int word) -> unsigned long long {
      int const b = n - 64 * word;
      return b <= 0 ? 0ull : b >= 64 ? ~0ull : (1ull << b) - 1ull;
    };
    own_words[ptid] = below(last, ptid) & ~below(first, ptid);
  }
  producer_sync();
  // Producer thread p adopts call tokens p + 128 j (j < 4). Every pending
  // record of the thread is requested at once each round (one round trip per
  // round, not one per token); this group's records were written by this rank
  // or a group mate, the other group's crossed from its ranks (system scope
  // loads read both). The first phase ends once this group's tokens are all
  // adopted (CTA-wide count: region 1 is published then), the second once
  // every token is.
  constexpr int kAdoptTokens = kMaxTokens / kProducers;
  static_assert(kAdoptTokens * kProducers == kMaxTokens);
  uint32_t const parity = generation & 1u;
  unsigned pending = 0;
#pragma unroll
  for (int j = 0; j < kAdoptTokens; ++j)
    if (ptid + kProducers * j < tokens)
      pending |= 1u << j;
  auto adopt_round = [&]() {
    uint4 record[kAdoptTokens];
#pragma unroll
    for (int j = 0; j < kAdoptTokens; ++j)
      if (pending & (1u << j))
        record[j] = record_load_sys(route_record(a, a.rank, parity, ptid + kProducers * j));
    // The landed records are adopted in a rolled loop (one copy of the
    // adoption in the once-per-call instruction stream); record j is picked
    // from the registers by select.
    static_assert(kAdoptTokens == 4);
#pragma unroll 1
    for (int j = 0; j < kAdoptTokens; ++j) {
      uint4 const r = j == 0 ? record[0] : j == 1 ? record[1] : j == 2 ? record[2] : record[3];
      if ((pending & (1u << j)) && r.w == generation) {
        int const t = ptid + kProducers * j;
        adopt_record(t, r);
        pending &= ~(1u << j);
        if (t >= first && t < last)
          atomicAdd(adopted, 1);
      }
    }
  };
  // This group's tokens [first, last) as a kMaxTokens-bit mask; only the
  // call's `words` 64-bit words (tokens 0..64 words - 1) are ever set.
  int const words = (tokens + 63) / 64;
  auto own_word = [&](int w) -> unsigned long long { return own_words[w]; };
  int const e = ptid, lane = ptid & 31, warp = ptid / 32;
  int own_count = 0, cold_rank = 0, n_cold = 0;
  bool is_own = false, hot = false;
  // The two adoption phases in one rolled loop (one copy of the round in the
  // once-per-call instruction stream, fetched cold): phase 0 ends once this
  // group's tokens are all adopted (CTA-wide count), then region 1 is
  // published; phase 1 once every token is.
#pragma unroll 1
  for (int phase = 0;; ++phase) {
#pragma unroll 1
    for (int spins = 0; phase == 0 || pending; ++spins) {
      adopt_round();
      if (!pending || (phase == 0 && *reinterpret_cast<int volatile *>(adopted) >= last - first))
        break;
      if (spins > 1)
        __nanosleep(32);
    }
    producer_sync();
    if (phase > 0)
      break;
#pragma unroll 1
    for (int w = 0; w < words; ++w)
      own_count += __popcll(masks[E * w + e] & own_word(w));
    is_own = own_count != 0;
    hot = own_count > kChunk;
    // Region 1 ranks (cold own experts, ascending).
    uint32_t const ballot = __ballot_sync(0xffffffffu, is_own && !hot);
    auto ballots = smem_at<uint32_t>(kOwnBallot);
    if (lane == 0)
      ballots[warp] = ballot;
    producer_sync();
    cold_rank = __popc(ballot & ((1u << lane) - 1u));
#pragma unroll
    for (int w = 0; w < kProducers / 32; ++w) {
      int const c = __popc(ballots[w]);
      cold_rank += w < warp ? c : 0;
      n_cold += c;
    }
    if (is_own && !hot)
      group_expert[cold_rank] = uint8_t(e);
    if (ptid == 0)
      *smem_at<int>(kOwnGroups) = n_cold;
    producer_sync();
    if (ptid == 0)
      arrive_bar(bar(kBarGroupsOwn));
  }
  // Every route record is adopted (the producers met after their last
  // adoption): the token masks are complete. The producer warps go on to
  // stage 2 (the CTA's first unit, when it is an own-first early unit, needs
  // no table: early_first_unit); the epilogue warps build the tables
  // (build_tables) and place the routes.
  if (ptid == 0)
    arrive_bar(bar(kBarAdopted));
}
// The group tables (numbering, sizes, widths, first route slots, the
// experts' route counts and prefix counts of the route slot placement), built
// by the four epilogue warps once every route record is adopted (x = tid: the
// thread of expert x), while the producer warps already run stage 2: the
// expert's own-group route count and region-1 rank are those the producers
// derived in the first adoption phase (the own group's mask bits are complete
// then; its rank from their per-warp ballots).
__device__ inline void build_tables(Args const &a, int x) {
  int const tokens = a.tokens;
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_expert = smem_at<uint8_t>(kGroupExpert);
  auto group_size = smem_at<uint8_t>(kGroupSize);
  auto group_first = smem_at<uint16_t>(kGroupFirst);
  auto group_width = smem_at<uint8_t>(kGroupN);
  auto own_words = smem_at<unsigned long long>(kOwnWords);
  int const words = (tokens + 63) / 64;
  auto own_word = [&](int w) -> unsigned long long { return own_words[w]; };
  int const e = x, lane = x & 31, warp = x / 32;
  int own_count = 0;
#pragma unroll 1
  for (int w = 0; w < words; ++w)
    own_count += __popcll(masks[E * w + e] & own_word(w));
  bool const is_own = own_count != 0, hot = own_count > kChunk;
  int const n_cold = *smem_at<int>(kOwnGroups);
  auto ballots = smem_at<uint32_t>(kOwnBallot);
  int cold_rank = __popc(ballots[warp] & ((1u << lane) - 1u));
#pragma unroll
  for (int w = 0; w < kProducers / 32; ++w)
    cold_rank += w < warp ? __popc(ballots[w]) : 0;
  // The expert's route count, and per word the exclusive prefix counts of its
  // own-group and other-group routes (for the route slots below).
  auto prefix = smem_at<uint32_t>(kMaskPrefix);
  int count = 0, own_pre = 0, other_pre = 0;
#pragma unroll 1
  for (int w = 0; w < words; ++w) {
    unsigned long long const m = masks[E * w + e];
    prefix[E * w + e] = uint32_t(own_pre) | (uint32_t(other_pre) << 16);
    int const o = __popcll(m & own_word(w)), c = __popcll(m);
    own_pre += o;
    other_pre += c - o;
    count += c;
  }
  smem_at<uint32_t>(kExpertCounts)[e] = uint32_t(own_count) | (uint32_t(count) << 16);
  int const width = width_bucket(count);
  // Split width 8, 16 or 32 as a shift.
  int const splits = (count + width - 1) >> (width == kChunk ? 3 : width == kWideN ? 4 : 5);
  // Two packed scans over the experts. A: this expert's groups in region 2
  // (hot: all of them) and region 3 (the cold experts' further groups, the
  // other group's experts' groups), and its region-1 routes (a cold own
  // expert's first group); B: its region-2 and region-3 routes. Every field's
  // total fits its bits (groups <= kMaxGroups < 2^9, routes <= kMaxRoutes <
  // 2^14 / 2^16), so the exclusive sums give each group's number and its first
  // route slot directly: region 1, then region 2, then region 3, each in
  // expert order, an expert's splits adjacent and full but the last.
  static_assert(kMaxGroups < 512 && kMaxRoutes < (1 << 14));
  int const size0 = min(width, count);
  bool const cold_own = is_own && !hot;
  uint32_t const packed_a = uint32_t(hot ? splits : 0) |
                            (uint32_t(hot ? 0 : splits - (is_own ? 1 : 0)) << 9) |
                            (uint32_t(cold_own ? size0 : 0) << 18);
  uint32_t const packed_b = uint32_t(hot ? count : 0) | (uint32_t(hot        ? 0
                                                                  : cold_own ? count - size0
                                                                             : count)
                                                         << 16);
  uint32_t scan_a = packed_a, scan_b = packed_b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t const other_a = __shfl_up_sync(0xffffffffu, scan_a, d);
    uint32_t const other_b = __shfl_up_sync(0xffffffffu, scan_b, d);
    if (lane >= d) {
      scan_a += other_a;
      scan_b += other_b;
    }
  }
  // Scan B's warp totals reuse the region-1 ballots (every thread read them
  // above, before this barrier).
  auto totals = smem_at<uint32_t>(kScanTotals);
  auto totals_b = smem_at<uint32_t>(kOwnBallot);
  epilogue_sync();
  if (lane == 31) {
    totals[warp] = scan_a;
    totals_b[warp] = scan_b;
  }
  static_assert(kProducers / 32 == 4 && kScanTotals + 4 * 4 <= kHotGroups);
  epilogue_sync();
  uint32_t before_a = scan_a - packed_a, before_b = scan_b - packed_b, all_a = 0, all_b = 0;
#pragma unroll
  for (int w = 0; w < kProducers / 32; ++w) {
    before_a += w < warp ? totals[w] : 0u;
    before_b += w < warp ? totals_b[w] : 0u;
    all_a += totals[w];
    all_b += totals_b[w];
  }
  int const hot_total = int(all_a & 511u), late_total = int((all_a >> 9) & 511u);
  int const region1_routes = int(all_a >> 18), region2_routes = int(all_b & 0xffffu);
  // Group of split s of this expert: hot experts' groups are adjacent in
  // region 2; a cold own expert's split 0 is in region 1, its further splits
  // and every split of the other group's experts in region 3.
  int const base =
      hot ? n_cold + int(before_a & 511u) : n_cold + hot_total + int((before_a >> 9) & 511u);
  auto group_of = [&](int split) {
    return hot ? base + split : is_own ? (split == 0 ? cold_rank : base + split - 1) : base + split;
  };
  // First route slot of split s: region-1 routes before this expert's; the
  // region-1 total plus the region-2 routes before it; or both totals plus
  // the region-3 routes before it.
  int const first_hot = region1_routes + int(before_b & 0xffffu);
  int const first_late = region1_routes + region2_routes + int(before_b >> 16);
  auto first_of = [&](int split) {
    return hot        ? first_hot + split * width
           : cold_own ? (split == 0 ? int(before_a >> 18) : first_late + (split - 1) * width)
                      : first_late + split * width;
  };
  auto expert_group0 = smem_at<uint16_t>(kExpertGroup0);
  auto expert_groupn = smem_at<uint16_t>(kExpertGroupN);
  expert_group0[e] = uint16_t(group_of(0));
  expert_groupn[e] = uint16_t(cold_own ? base - 1 : base);
#pragma unroll 1
  for (int split = 0; split < splits; ++split) {
    int const g = group_of(split);
    // A cold own expert's first group (region 1) was numbered by the
    // producers before the adoption ended (its expert is read by the early
    // first unit meanwhile).
    if (!(cold_own && split == 0))
      group_expert[g] = uint8_t(e);
    int const size = min(width, count - split * width);
    group_size[g] = uint8_t(size);
    group_width[g] = uint8_t(width_bucket(size));
    group_first[g] = uint16_t(first_of(split));
  }
  if (x == kProducers - 1) {
    *smem_at<int>(kGroupTotal) = n_cold + hot_total + late_total;
    *smem_at<int>(kHotGroups) = hot_total;
  }
  // The tables are complete: the route slot placement (place_routes) reads
  // them; once every slot is stored (and every placer's reads of the masks and
  // route ids are ordered before the producer's first page into ring slot 2),
  // epilogue thread 0 publishes the groups (kBarGroups).
  epilogue_sync();
}
__device__ __forceinline__ int group_total() { return *smem_at<int>(kGroupTotal); }
__device__ __forceinline__ int own_groups() { return *smem_at<int>(kOwnGroups); }
__device__ __forceinline__ int hot_groups() { return *smem_at<int>(kHotGroups); }
// Claim order of the groups (FC1 tickets, then FC2 tickets, both by
// position): the region-1 groups the first tickets of the routed CTAs cover
// (prefix, requested early), then region 2 (the hot experts, whose groups
// the most tokens wait on), then the rest of region 1, then region 3. With
// at most `prefix` region-1 groups this is the numbering itself.
__device__ __forceinline__ int claim_prefix(int routed) {
  return min(own_groups(), (routed + kFc1Units - 1) / kFc1Units);
}
__device__ __forceinline__ int group_at(int k, int routed) {
  int const cold = own_groups(), hot = hot_groups(), p = claim_prefix(routed);
  if (k < p || k >= cold + hot)
    return k;
  return k < p + hot ? cold + (k - p) : p + (k - p - hot);
}
__device__ __forceinline__ int group_expert(int g) { return smem_at<uint8_t>(kGroupExpert)[g]; }
__device__ __forceinline__ int group_size(int g) { return smem_at<uint8_t>(kGroupSize)[g]; }
// MMA width of group g: 8, 16 or 32 columns.
__device__ __forceinline__ int group_n(int g) { return smem_at<uint8_t>(kGroupN)[g]; }
__device__ __forceinline__ int group_route(int g, int n) {
  return smem_at<uint16_t>(kGroupRoutes)[smem_at<uint16_t>(kGroupFirst)[g] + n];
}
} // namespace mega_moe_b17_64::kernels
