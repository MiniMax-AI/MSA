#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/common/tma.cuh"

namespace moe_b7_16::kernels {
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
// group. Warp 0 requests the two 16 KiB weight pages once; all four producer
// warps store each chunk's BF16 token codes (16 bytes per K) in its own
// buffer, which the consumer warps expand into exact FP32 operand pairs and
// reduce with the b1 kernel's FP32 order: sequential K per lane,
// the kq pair tree within a warp, then warp order. The first four chunks
// (kRouterPreload, a whole pass) are loaded before the CTA's entry barrier,
// any later ones right after (never waiting for a pass); a pass reduces up to
// four chunks (each accumulator keeps its own sequence, so the pass split
// changes no logit).
constexpr int kRouterPartialChunk = 8 * 128; // floats: [warp][expert][token]
// Thread 0 arms the two weight-page barriers right after their initialization;
// lane l of warp 0 then requests row l % 16 of page l / 16 (the request issue
// is spread over the warp: nothing else precedes these pages).
__device__ inline void router_weights_arm() {
  expect_bytes(bar(kBarRouterPage), 16 * kRouterK * 4);
  expect_bytes(bar(kBarRouterPage + 8), 16 * kRouterK * 4);
}
__device__ inline void router_weights(Args const &a, int job, int lane) {
  uint8_t *const smem = dynamic_smem();
  int const tile = job / kRouterSplits, split = job % kRouterSplits;
  int const stage = lane / 16, row = lane % 16;
  int const k0 = split * (H / kRouterSplits) + stage * kRouterK;
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0],[%1],%2,[%3],%4;" ::"r"(smem_address(smem + kRing + stage * kRouterWeightPage +
                                                          row * kRouterStride * 4)),
               "l"(a.router_weight + size_t(tile * 16 + row) * H + k0), "r"(kRouterK * 4),
               "r"(bar(kBarRouterPage + stage * 8)), "l"(evict_first_policy())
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
    x.v[t] = *reinterpret_cast<uint2 const *>(rows + size_t(t) * H);
}
// The chunk's BF16 codes of K kk, token pairs (t0,t1),(t2,t3),(t4,t5),(t6,t7),
// are stored as one 16-byte word; then the buffer is published. The consumers
// expand them (exactly) into FP32 operand pairs: half the shared-memory bytes
// of storing the expanded pairs, the router's critical resource.
__device__ __forceinline__ void router_store_chunk(int ptid, int chunk, RouterWords const &x) {
  uint8_t *const smem = dynamic_smem();
  int const stage = ptid / 64, kk0 = 4 * (ptid % 64);
  uint8_t *const xs = smem + kRouterX + chunk * kRouterXBuffer + stage * kRouterK * 16;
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
  // The stores are ordered before any later async-proxy write of the token
  // buffers (after the router has retired).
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
// experts 2m + eh (m < 8; with the 4-mod-32 row stride the two halves' words
// sit in distinct banks): per K a warp reads eight weight words and each
// lane its chunk's eight tokens once (twelve shared-memory wavefronts per K
// and warp for four chunks, the pass's limiting resource). One copy of the
// pass for every count (once-per-call code is fetched cold).
__device__ __forceinline__ void router_pass(Args const &a, int job, int tid, uint32_t generation,
                                            int first, int chunk0, int NC) {
  uint8_t *const smem = dynamic_smem();
  int const warp = tid / 32, lane = tid & 31, c = lane >> 3, eh = (lane >> 2) & 1, kq = lane & 3;
  int const stage = warp / 4, kbase = (warp & 3) * 64;
  float const *const wp =
      reinterpret_cast<float const *>(smem + kRing + stage * kRouterWeightPage) +
      eh * kRouterStride + kbase + kq;
  float *const partials = reinterpret_cast<float *>(smem + kRouterPartials);
#pragma unroll 1
  for (int i = 0; i < NC; ++i)
    wait_bar(bar(kBarXFull + (chunk0 + i) * 8), 0);
  int const mine = c < NC ? c : 0;
  uint8_t const *const xp = smem + kRouterX + (chunk0 + mine) * kRouterXBuffer +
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
      uint32_t const b = __float_as_uint(wp[2 * m * kRouterStride + 4 * j]);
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
  int const warp = tid / 32, stage = warp / 4;
  int const first = group_begin(a, own_group(a));
  // The chunks this rank routes (its share of the group's under the split).
  int const chunks = router_chunks(a);
  wait_bar(bar(kBarRouterPage + stage * 8), 0);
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
    // Passes of up to four of this rank's chunks (none on a rank of a split
    // group with fewer chunks than ranks; one pass up to sixteen group chunks).
#pragma unroll 1
  for (int c0 = 0; c0 < chunks; c0 += kRouterPass4) {
    router_pass(a, job, tid, generation, first, c0, min(kRouterPass4, chunks - c0));
    // The pass's records are stored (router_pass ends at a consumer barrier):
    // timing only, the records carry their own readiness.
    if (tid == 0)
      *reinterpret_cast<int volatile *>(smem_at<int>(kRouterPassesDone)) = c0 / kRouterPass4 + 1;
  }
  // Every consumer has finished reading the router pages, token buffers and
  // partials: each consumer orders its generic accesses before any later
  // async-proxy write of them, then the retired barrier publishes it (the
  // builder waits for it before its group construction).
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
// One warp's top-4 selection over 128 experts (four per lane) with the b1
// kernel's exact tie (lowest expert id first), NaN and normalization rules.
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
__device__ __forceinline__ uint8_t *route_record(Args const &a, int receiver, uint32_t parity,
                                                 int t) {
  return a.arena[receiver] + kRouteLines + size_t(parity) * kRouteLineParity + size_t(t) * kLine;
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
// to this rank and to the peer rank of the other group.
// dry: the selector's warm-up pass (route kernel, right after its token
// chunks are produced, while its router pass runs): every partial reads as
// present (no load), the selection runs on the dummy logits and no route
// record is stored; the real pass then runs the same code warm. The flag
// goes through an opaque move at each use.
__device__ __forceinline__ bool select_dry(bool dry) {
  uint32_t d;
  asm volatile("mov.u32 %0, %1;" : "=r"(d) : "r"(dry ? 1u : 0u));
  return d != 0u;
}
__device__ inline void select_routes(Args const &a, int role, int ptid, float bias,
                                     uint32_t generation, bool dry) {
  float *const raw_s = smem_at<float>(kSelectScratch);
  float *const score_s = raw_s + E;
  int const t = group_begin(a, own_group(a)) + role, lane = ptid & 31, e = ptid;
  uint64_t const *records = router_records(a) + size_t(t) * E + e;
  float part[kRouterSplits];
  uint32_t pending = (1u << kRouterSplits) - 1u;
  for (int spins = 0; pending; ++spins) {
    uint64_t value[kRouterSplits];
    bool const d = select_dry(dry);
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      if (pending & (1u << split))
        value[split] = d ? uint64_t(generation) << 32
                         : router_record_load(records + size_t(split) * kMaxTokens * E);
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
    bool const real = !select_dry(dry);
    if (lane == 0 && real)
      record_store(route_record(a, a.rank, parity, t), packed, w01, w23, generation);
    else if (lane > 0 && lane < WORLD && (router_split(a) || lane == GROUP_RANKS) && real)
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

// The builder CTA adopts all route records and builds the groups (ranks
// number their groups independently); the routed CTAs of the FC1 and FC2
// kernels import its tables. A token selects distinct experts, so one token
// mask per expert determines every group. Each expert's routes are ordered
// with this rank's group's tokens first (in token order), then the other
// group's, and split
// into groups of its split width (width_bucket of its route count: one N8
// group for at most eight routes, one N16 group for at most sixteen, else
// groups of at most 32); a group's MMA width is the bucket of its own size.
// Numbering = claim order (FC1 tickets, then FC2 tickets, both by group):
//   0. groups 0..p-1, the claim prefix: the first groups of the first p
//      experts the local tokens selected at most kLocalCold times (cold),
//      experts ascending, p = min(n_cold, ceil(R / 3)) (the groups the first
//      tickets of the R routed CTAs cover). The local tokens are this
//      group's tokens whose route records this rank wrote itself (it
//      selected them: no link crossing), or all of this group's tokens on a
//      rank that selects none;
//   1. every group of each expert this rank's group selected more than
//      kChunk times (hot), but a prefix expert's first, experts ascending,
//      an expert's groups adjacent: their FC1 and FC2 tickets are adjacent
//      too, so the passes over one expert's weights run at the same time on
//      different CTAs and share them in L2 instead of streaming them from
//      HBM again;
//   2. the first group of every other expert this rank's group selected
//      (cold own) outside the prefix, experts ascending;
//   3. the remaining groups (further groups of the cold own experts, and the
//      experts only the other group selected), experts ascending.
// The prefix depends only on the local tokens' routes: it is numbered as
// soon as they are adopted, while the group mates' and the other group's
// records still cross the links. Producer warps run this; thread 0
// publishes the tables. An expert's routes take its own contiguous run of
// route slots (experts ascending), its groups consecutive pieces of it.
// A prefix expert holds at most kLocalCold of the local tokens' routes: an
// expert that would split (more than kMaxWidth routes in the call) rarely
// qualifies, so its passes stay adjacent.
constexpr int kLocalCold = 2;
// The claim prefix covers the groups of the routed CTAs' first tickets: FC1
// tickets come in triples (fc1_ticket, kTile0Every: tile 0, tile 1 and one
// tiles-2-5 unit per group), so the first R tickets lie in groups below
// ceil(R / kClaimPrefixDivisor).
constexpr int kClaimPrefixDivisor = 3;
__device__ inline void build_groups(Args const &a, int ptid, int routed, uint32_t generation,
                                    bool warm) {
  int const tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  auto records_s = smem_at<uint4>(kRouteIds);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_expert = smem_at<uint8_t>(kGroupExpert);
  auto group_size = smem_at<uint8_t>(kGroupSize);
  auto group_routes = smem_at<uint16_t>(kGroupRoutes);
  auto group_first = smem_at<uint16_t>(kGroupFirst);
  auto group_width = smem_at<uint8_t>(kGroupN);
  auto adopted = smem_at<int>(kOwnAdopted);
  // Only the call's words (tokens + 63) / 64 are set and read below. The
  // once-per-call loops over mask words stay rolled (fetched cold).
#pragma unroll 1
  for (int w = 0; w < (tokens + 63) / 64; ++w)
    masks[E * w + ptid] = 0ull;
  // Thread 0's warm-up decision holds for all four producer warps (their
  // passes meet at the same barriers).
  if (ptid == 0) {
    *adopted = 0;
    *smem_at<int>(kBuildWarm) = warm ? 1 : 0;
  }
  producer_sync();
  bool const warm_up = *reinterpret_cast<int volatile *>(smem_at<int>(kBuildWarm)) != 0;
  // The local tokens: under the router split this rank's chunks q, q + 4, ...
  // of its group (their records are its own); a rank that routes no chunk,
  // or every rank of an unsplit group, takes all of its group's tokens.
  int const local_chunks = router_split(a) ? router_chunks(a) : 0;
  bool const local_all = local_chunks == 0;
  int const n_local = local_all ? last - first : local_chunks * kChunk;
  // Within a 64-bit mask word, the local chunks of a split group are byte c0
  // and byte c0 + 4 (first is a multiple of kChunk).
  int const c0 = ((a.rank & (GROUP_RANKS - 1)) + first / kChunk) & (GROUP_RANKS - 1);
  unsigned long long const local_pattern =
      local_all ? ~0ull : (0xffull << (8 * c0)) | (0xffull << (8 * (c0 + 4)));
  auto is_local = [&](int t) {
    return t >= first && t < last &&
           (local_all ||
            (((t - first) / kChunk) & (GROUP_RANKS - 1)) == (a.rank & (GROUP_RANKS - 1)));
  };
  // Producer thread p adopts call tokens p + 128 j (j < 2). Every pending
  // record of the thread is requested at once each round (one round trip per
  // round, not one per token); the local records were written by this rank
  // (or a group mate, local_all), the others crossed from their ranks (system
  // scope loads read both). The first phase ends once the local tokens are
  // all adopted (CTA-wide count: the prefix is published then), the second
  // once every token is.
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
#pragma unroll
    for (int j = 0; j < kAdoptTokens; ++j)
      if ((pending & (1u << j)) && record[j].w == generation) {
        int const t = ptid + kProducers * j;
        adopt_record(t, record[j]);
        pending &= ~(1u << j);
        if (is_local(t))
          atomicAdd(adopted, 1);
      }
  };
  // This group's tokens [first, last) as a kMaxTokens-bit mask; only the
  // call's `words` 64-bit words (tokens 0..64 words - 1) are ever set.
  int const words = (tokens + 63) / 64;
  auto below = [](int n, int word) -> unsigned long long {
    int const b = n - 64 * word;
    return b <= 0 ? 0ull : b >= 64 ? ~0ull : (1ull << b) - 1ull;
  };
  auto own_word = [&](int w) -> unsigned long long { return below(last, w) & ~below(first, w); };
  int const e = ptid, lane = ptid & 31, warp = ptid / 32;
  int cold_rank = 0, n_cold = 0;
  bool cold = false;
  // Once-per-call code runs with a cold instruction cache, and the group
  // construction below is on the call's critical path (the FC1 kernel's
  // stream follows the route kernel). With `warm` (the builder's producers
  // would otherwise idle until the records arrive), pass 0 runs the
  // construction's code once on empty tables before any record is adopted: no
  // route (the masks are still zero), every route id zeroed (the slot loop
  // then reads expert 0 and stores slot 0 only), no group, nothing published.
  // Pass 1 adopts the records and builds the tables, overwriting everything
  // pass 0 stored, with its code resident.
#pragma unroll 1
  for (int pass = warm_up ? 0 : 1; pass < 2; ++pass) {
    if (pass == 0) {
#pragma unroll 1
      for (int t = ptid; t < tokens; t += kProducers)
        records_s[t] = make_uint4(0u, 0u, 0u, 0u);
      producer_sync();
    } else {
      // The two adoption phases in one rolled loop (one copy of the round in the
      // once-per-call instruction stream, fetched cold): phase 0 ends once the
      // local tokens are all adopted (CTA-wide count), then the prefix is
      // published; phase 1 once every token is.
#pragma unroll 1
      for (int phase = 0;; ++phase) {
#pragma unroll 1
        for (int spins = 0; phase == 0 || pending; ++spins) {
          adopt_round();
          if (!pending || (phase == 0 && *reinterpret_cast<int volatile *>(adopted) >= n_local))
            break;
          if (spins > 1)
            __nanosleep(32);
        }
        producer_sync();
        if (phase > 0)
          break;
        // Every local token is adopted (the masks may hold other tokens too).
        int local_count = 0;
#pragma unroll 1
        for (int w = 0; w < words; ++w)
          local_count += __popcll(masks[E * w + e] & own_word(w) & local_pattern);
        cold = local_count > 0 && local_count <= kLocalCold;
        // Prefix ranks (cold local experts, ascending).
        uint32_t const ballot = __ballot_sync(0xffffffffu, cold);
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
        // Only the claim prefix is numbered here (groups 0..p-1, the first units
        // of the routed CTAs).
        int const p = min(n_cold, (routed + kClaimPrefixDivisor - 1) / kClaimPrefixDivisor);
        if (cold && cold_rank < p)
          group_expert[cold_rank] = uint8_t(e);
        if (ptid == 0)
          *smem_at<int>(kOwnGroups) = p;
        producer_sync();
      }
    }
    int const p =
        pass == 0 ? 0 : min(n_cold, (routed + kClaimPrefixDivisor - 1) / kClaimPrefixDivisor);
    bool const in_prefix = cold && cold_rank < p;
    // The expert's route count, its own-group count, and per word the
    // exclusive prefix counts of its own-group and other-group routes (for the
    // route slots below).
    auto prefix = smem_at<uint32_t>(kMaskPrefix);
    int count = 0, own_count = 0, own_pre = 0, other_pre = 0;
#pragma unroll 1
    for (int w = 0; w < words; ++w) {
      unsigned long long const m = masks[E * w + e];
      prefix[E * w + e] = uint32_t(own_pre) | (uint32_t(other_pre) << 16);
      int const o = __popcll(m & own_word(w)), c = __popcll(m);
      own_pre += o;
      other_pre += c - o;
      own_count += o;
      count += c;
    }
    smem_at<uint32_t>(kExpertCounts)[e] = uint32_t(own_count) | (uint32_t(count) << 16);
    bool const is_own = own_count != 0, hot = own_count > kChunk;
    int const width = width_bucket(count);
    // Split width 8, 16 or 32 as a shift.
    int const splits = (count + width - 1) >> (width == kChunk ? 3 : width == kWideN ? 4 : 5);
    // Two packed scans over the experts. A: this expert's groups in region 1
    // (hot), region 2 (a cold own expert's first group outside the prefix) and
    // region 3 (the cold own experts' further groups, the other group's
    // experts' groups); B: its routes (the first route slot of its run). Every
    // field's total fits its bits (groups <= kMaxGroups < 2^9, routes <=
    // kMaxRoutes < 2^16), so the exclusive sums give each group's number
    // directly: the prefix, then region 1, region 2, region 3, each in expert
    // order, an expert's splits adjacent and full but the last.
    static_assert(kMaxGroups < 512 && kMaxRoutes < (1 << 16));
    int const lead = in_prefix ? 1 : 0;
    uint32_t const packed_a = uint32_t(hot ? splits - lead : 0) |
                              (uint32_t(is_own && !hot && !in_prefix ? 1 : 0) << 9) |
                              (uint32_t(hot      ? 0
                                        : is_own ? splits - 1
                                                 : splits)
                               << 18);
    uint32_t const packed_b = uint32_t(count);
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
    // Scan B's warp totals reuse the prefix ballots (read before the second
    // adoption phase's barrier).
    auto totals = smem_at<uint32_t>(kScanTotals);
    auto totals_b = smem_at<uint32_t>(kOwnBallot);
    if (lane == 31) {
      totals[warp] = scan_a;
      totals_b[warp] = scan_b;
    }
    static_assert(kProducers / 32 == 4 && kScanTotals + 4 * 4 <= kHotGroups);
    producer_sync();
    uint32_t before_a = scan_a - packed_a, before_b = scan_b - packed_b, all_a = 0;
#pragma unroll
    for (int w = 0; w < kProducers / 32; ++w) {
      before_a += w < warp ? totals[w] : 0u;
      before_b += w < warp ? totals_b[w] : 0u;
      all_a += totals[w];
    }
    int const hot_total = int(all_a & 511u), cold_total = int((all_a >> 9) & 511u);
    int const late_total = int((all_a >> 18) & 511u);
    // Group of split s of this expert: a prefix expert's split 0 is its prefix
    // group; a hot expert's (other) splits are adjacent in region 1; a cold own
    // expert's split 0 is in region 2 (unless in the prefix), its further
    // splits and every split of the other group's experts in region 3.
    int const base_hot = p + int(before_a & 511u);
    int const cold_group = p + hot_total + int((before_a >> 9) & 511u);
    int const base_late = p + hot_total + cold_total + int((before_a >> 18) & 511u);
    auto group_of = [&](int split) {
      return split == 0 && in_prefix ? cold_rank
             : hot                   ? base_hot + split - lead
             : !is_own               ? base_late + split
             : split == 0            ? cold_group
                                     : base_late + split - 1;
    };
    // The expert's run of route slots starts at the routes of the experts
    // before it; split s takes slots s * width ...
    int const run = int(before_b);
    auto expert_run = smem_at<uint16_t>(kExpertGroup0);
    expert_run[e] = uint16_t(run);
    // Rolled: an expert has at most a few splits (usually one), and the loop is
    // once-per-call code fetched cold on the call's critical path.
#pragma unroll 1
    for (int split = 0; split < splits; ++split) {
      int const g = group_of(split);
      group_expert[g] = uint8_t(e);
      int const size = min(width, count - split * width);
      group_size[g] = uint8_t(size);
      group_width[g] = uint8_t(width_bucket(size));
      group_first[g] = uint16_t(run + split * width);
    }
    if (ptid == kProducers - 1) {
      *smem_at<int>(kGroupTotal) = p + hot_total + cold_total + late_total;
      *smem_at<int>(kHotGroups) = hot_total;
    }
    producer_sync();
    // Every route takes its slot directly (not one expert's routes in a serial
    // chain per thread): an expert's routes are ordered this group's tokens
    // first, then the other group's, each in token order, so route (t, k)
    // is number n = the expert's routes from tokens ordered before t: the
    // prefix count of the earlier words plus the routes of t's own word below
    // t (one mask word per route), at slot run + n of its expert's run.
    // Two routes per round (routes r0 + 128 q): branch-free (a route beyond
    // the call reads route r0's tables and stores nothing), so their table
    // reads are in flight together; then their slots are stored. (Two, not
    // four: the round is once-per-call code fetched cold on the call's critical
    // path, and half its instructions outweigh two more rounds.)
    auto counts = smem_at<uint32_t>(kExpertCounts);
    constexpr int kSlotBatch = 2;
    int const routes = tokens * K;
#pragma unroll 1
    for (int r0 = ptid; r0 < routes; r0 += kSlotBatch * kProducers) {
      int slot[kSlotBatch];
#pragma unroll
      for (int q = 0; q < kSlotBatch; ++q) {
        int const r = r0 + q * kProducers < routes ? r0 + q * kProducers : r0;
        int const t = r / K, k = r % K, v = t >> 6;
        int const ex = int((records_s[t].x >> (8 * k)) & 255u);
        bool const own_t = t >= first && t < last;
        unsigned long long const m = masks[E * v + ex], b = (1ull << (t & 63)) - 1ull;
        unsigned long long const ow = below(last, v) & ~below(first, v);
        uint32_t const pre = prefix[E * v + ex], cnt = counts[ex];
        int const own_n = int(pre & 0xffffu) + __popcll(m & ow & b);
        int const other_n = int(cnt & 0xffffu) + int(pre >> 16) + __popcll(m & ~ow & b);
        slot[q] = int(expert_run[ex]) + (own_t ? own_n : other_n);
      }
#pragma unroll
      for (int q = 0; q < kSlotBatch; ++q)
        if (r0 + q * kProducers < routes)
          group_routes[slot[q]] = uint16_t(r0 + q * kProducers);
    }
    // The masks and route ids (ring slot 2) are dead: their generic accesses
    // are ordered before any later async-proxy write of the slot.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    producer_sync();
    if (ptid == 0 && pass == 1)
      arrive_bar(bar(kBarGroups));
  }
}
__device__ __forceinline__ int group_total() { return *smem_at<int>(kGroupTotal); }
// Claim order of the groups (FC1 tickets, then FC2 tickets, both by
// position): the numbering itself (build_groups).
__device__ __forceinline__ int group_at(int k) { return k; }
__device__ __forceinline__ int group_expert(int g) { return smem_at<uint8_t>(kGroupExpert)[g]; }
__device__ __forceinline__ int group_size(int g) { return smem_at<uint8_t>(kGroupSize)[g]; }
// MMA width of group g: 8, 16 or 32 columns.
__device__ __forceinline__ int group_n(int g) { return smem_at<uint8_t>(kGroupN)[g]; }
__device__ __forceinline__ int group_route(int g, int n) {
  return smem_at<uint16_t>(kGroupRoutes)[smem_at<uint16_t>(kGroupFirst)[g] + n];
}
} // namespace moe_b7_16::kernels
