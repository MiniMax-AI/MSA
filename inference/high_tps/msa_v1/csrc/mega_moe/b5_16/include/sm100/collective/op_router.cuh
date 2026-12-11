#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b5_16::kernels {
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
// K512 split j%12, for every chunk of eight tokens of this rank's group.
// Producer warp 0 loads the two 16 KiB weight pages once; all four producer
// warps store each chunk's BF16 token codes (16 bytes per K) in its own
// buffer, which the consumer warps expand into exact FP32 operand pairs and
// reduce with the b1 kernel's FP32 order: sequential K per lane,
// the kq pair tree within a warp, then warp order. The first two chunks are
// loaded before the CTA's entry barrier, the later ones (at most two more)
// right after (never waiting for a pass); a pass reduces up to two chunks
// (each accumulator keeps its own sequence, so the pass split changes no
// logit).
constexpr int kRouterPartialChunk = 8 * 128; // floats: [warp][expert][token]
// Thread 0 arms the two weight-page barriers right after their initialization
// and requests both pages, one tensor load each (nothing else precedes them;
// a per-row bulk copy from every lane of a warp issues as a serial loop).
__device__ inline void router_weights_arm() {
  expect_bytes(bar(kBarRouterPage), 16 * kRouterK * 4);
  expect_bytes(bar(kBarRouterPage + 8), 16 * kRouterK * 4);
}
__device__ inline void router_weights(KernelArgs const &k, int job) {
  uint8_t *const smem = dynamic_smem();
  int const tile = job / kRouterSplits, split = job % kRouterSplits;
#pragma unroll
  for (int stage = 0; stage < 2; ++stage)
    tensor_load3(smem + kRing + stage * kRouterWeightPage, &k.maps.map[RouterWeight], 0, tile * 16,
                 (split * (H / kRouterSplits) + stage * kRouterK) / 32,
                 bar(kBarRouterPage + stage * 8), true);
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
// A split group of two or three chunks leaves ranks q >= chunks without a
// chunk of their own: such a rank routes chunk q - chunks a second time (the
// same instruction sequence on the same rows, so the same routes) and keeps
// its records to itself; the chunk's first router sends them to every other
// rank. Its claim prefix (early pages) then never waits for a group mate's
// records to cross.
// The group chunk that group rank q routes c-th.
__device__ __forceinline__ int router_chunk_of(Args const &a, int q, int c) {
  int const all = group_chunks(a);
  return all < kRouterSplitChunks ? c : q < all ? q + GROUP_RANKS * c : q - all;
}
// This rank's c-th router chunk (a chunk index within its group).
__device__ __forceinline__ int router_chunk(Args const &a, int c) {
  return router_chunk_of(a, a.rank & (GROUP_RANKS - 1), c);
}
// The number of chunks this rank routes.
__device__ __forceinline__ int router_chunks(Args const &a) {
  int const all = group_chunks(a), q = a.rank & (GROUP_RANKS - 1);
  return all < kRouterSplitChunks ? all : q < all ? (all - q + GROUP_RANKS - 1) / GROUP_RANKS : 1;
}
// Whether group rank q routes its group's token i (index within the group).
__device__ __forceinline__ bool routes_token_of(Args const &a, int q, int i) {
  int const all = group_chunks(a), chunk = i / kChunk;
  return all < kRouterSplitChunks ||
         (q < all ? (chunk & (GROUP_RANKS - 1)) == q : chunk == q - all);
}
// Whether this rank routes its group's token i (index within the group).
__device__ __forceinline__ bool routes_token(Args const &a, int i) {
  return routes_token_of(a, a.rank & (GROUP_RANKS - 1), i);
}
// Called before the entry barrier: the words of the first two chunks this
// rank routes (a rank routes at most kRouterBuffers chunks; the others are
// loaded right after the barrier).
constexpr int kRouterPreload = kRouterPassChunks;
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
__device__ inline void router_produce(Args const &a, int job, int ptid,
                                      RouterWords const (&x)[kRouterPreload]) {
  int const chunks = router_chunks(a);
#pragma unroll
  for (int c = 0; c < kRouterPreload; ++c)
    if (c < chunks)
      router_store_chunk(ptid, c, x[c]);
  // Chunks kRouterPreload.. of a group of more than eight chunks: loaded
  // together (one round trip), then stored.
  constexpr int kLate = kRouterBuffers - kRouterPreload;
  if (chunks > kRouterPreload) {
    RouterWords y[kLate];
#pragma unroll
    for (int c = 0; c < kLate; ++c)
      router_load_chunk(a, job, ptid, router_chunk(a, min(kRouterPreload + c, chunks - 1)), y[c]);
#pragma unroll
    for (int c = 0; c < kLate; ++c)
      if (kRouterPreload + c < chunks)
        router_store_chunk(ptid, kRouterPreload + c, y[c]);
  }
}

// One reduction pass over NC consecutive chunks chunk0.. (each accumulator
// runs exactly the single-chunk instruction sequence).
template <int NC>
__device__ __forceinline__ void router_pass(Args const &a, int job, int tid, uint32_t generation,
                                            int first, int chunk0) {
  uint8_t *const smem = dynamic_smem();
  int const warp = tid / 32, lane = tid & 31, e8 = lane / 4, kq = lane & 3;
  int const stage = warp / 4, kbase = (warp & 3) * 64;
  // Expert e8 (and e8 + 8, one swizzle atom later), column kbase + 4j + kq:
  // block (kbase + 4j) / 32, 16-byte chunk j % 8 swizzled by the row.
  uint8_t const *const w0b =
      smem + kRing + stage * kRouterWeightPage + (kbase / 32) * kRouterBlock + e8 * 128 + kq * 4;
  float *const partials = reinterpret_cast<float *>(smem + kRouterPartials);
  uint8_t const *xp[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    int const chunk = chunk0 + c;
    wait_bar(bar(kBarXFull + chunk * 8), 0);
    xp[c] = smem + kRouterX + chunk * kRouterXBuffer + stage * kRouterK * 16 + (kbase + kq) * 16;
  }
  // acc[c][s * 4 + p]: chunk c, expert e8 + 8s, token pair (2p, 2p+1).
  uint64_t acc[NC][8] = {};
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    int const off = (j / 8) * kRouterBlock + (((j & 7) ^ e8) << 4);
    uint32_t const b0 = *reinterpret_cast<uint32_t const *>(w0b + off);
    uint32_t const b1 = *reinterpret_cast<uint32_t const *>(w0b + 1024 + off);
    uint64_t const wa = uint64_t(b0) | (uint64_t(b0) << 32);
    uint64_t const wb = uint64_t(b1) | (uint64_t(b1) << 32);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      // The exact FP32 values of the BF16 pairs: (t0,t1),(t2,t3),(t4,t5),(t6,t7).
      // The low code moves up by a byte permute (ALU pipe), not a shift the
      // compiler lowers to an integer multiply on the FMA pipe the FFMA2s use.
      uint4 const v = *reinterpret_cast<uint4 const *>(xp[c] + j * 64);
      uint64_t const xv[4] = {
          uint64_t(__byte_perm(v.x, 0u, 0x1044u)) | (uint64_t(v.x & 0xffff0000u) << 32),
          uint64_t(__byte_perm(v.y, 0u, 0x1044u)) | (uint64_t(v.y & 0xffff0000u) << 32),
          uint64_t(__byte_perm(v.z, 0u, 0x1044u)) | (uint64_t(v.z & 0xffff0000u) << 32),
          uint64_t(__byte_perm(v.w, 0u, 0x1044u)) | (uint64_t(v.w & 0xffff0000u) << 32)};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(acc[c][p]) : "l"(wa), "l"(xv[p]));
        asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(acc[c][4 + p]) : "l"(wb), "l"(xv[p]));
      }
    }
  }
  // The kq pair tree (p0 + p1) + (p2 + p3) as a transposing exchange: each
  // level sends only the half of the sums the lane does not keep (12 shuffles
  // per chunk instead of 32), so lane kq ends with the sums of expert
  // e8 + 8 (kq & 1), tokens 4 (kq >> 1)..+3. An operand pair may arrive
  // swapped, which IEEE addition does not see.
  auto exchange = [](uint64_t send, uint64_t keep, int distance) {
    uint32_t const lo = __shfl_xor_sync(0xffffffffu, uint32_t(send), distance);
    uint32_t const hi = __shfl_xor_sync(0xffffffffu, uint32_t(send >> 32), distance);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(keep) : "l"(uint64_t(lo) | (uint64_t(hi) << 32)));
    return keep;
  };
  bool const odd = (kq & 1) != 0, high = (kq & 2) != 0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    uint64_t pair[4], quad[2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      pair[i] = exchange(odd ? acc[c][i] : acc[c][4 + i], odd ? acc[c][4 + i] : acc[c][i], 1);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      quad[i] = exchange(high ? pair[i] : pair[2 + i], high ? pair[2 + i] : pair[i], 2);
    *reinterpret_cast<uint4 *>(partials + c * kRouterPartialChunk + warp * 128 +
                               (e8 + 8 * (kq & 1)) * 8 + 4 * (kq >> 1)) =
        make_uint4(uint32_t(quad[0]), uint32_t(quad[0] >> 32), uint32_t(quad[1]),
                   uint32_t(quad[1] >> 32));
  }
  consumer_sync();
#pragma unroll
  for (int index = tid; index < 128 * NC; index += kConsumers) {
    int const c = index / 128, e = (index & 127) / 8, t = index & 7;
    float const *const part = partials + c * kRouterPartialChunk;
    float logit = part[e * 8 + t];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      logit += part[w * 128 + e * 8 + t];
    router_record_store(router_records(a) +
                            (size_t(job % kRouterSplits) * kMaxTokens + first +
                             router_chunk(a, chunk0 + c) * kChunk + t) *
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
    // Passes of up to two of this rank's chunks (one pass for a group of up to
    // eight chunks).
#pragma unroll 1
  for (int c0 = 0; c0 < chunks; c0 += kRouterPassChunks) {
    if (chunks - c0 >= 2)
      router_pass<2>(a, job, tid, generation, first, c0);
    else
      router_pass<1>(a, job, tid, generation, first, c0);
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
// The selection when some score is NaN (rare): out of line, so the common
// selection below falls straight through to the normalization instead of
// jumping over this code (once-per-call code is fetched cold). The four
// winners and their raw weights, in selection order, go to out[0..3] and
// out[4..7] (shared memory, written by lane 0).
__device__ __noinline__ void select_top4_nan(float r0, float r1, float r2, float r3, float s0,
                                             float s1, float s2, float s3, int lane,
                                             uint32_t *out) {
  float const raw[4] = {r0, r1, r2, r3}, score[4] = {s0, s1, s2, s3};
  bool used[4] = {};
#pragma unroll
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
    if (lane == 0) {
      out[selected] = uint32_t(winner);
      out[K + selected] = __float_as_uint(weight);
    }
  }
  __syncwarp();
}
// One warp's top-4 selection over 128 experts (four per lane) with the
// b1 kernel's exact tie, NaN and normalization rules. `scratch`:
// eight words of shared memory for the NaN selection's results.
__device__ inline void select_top4(float const (&raw)[4], float const (&score)[4], int lane,
                                   int (&ids)[K], float (&weights)[K], uint32_t *scratch) {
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
#pragma unroll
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
      ids[selected] = winner;
      weights[selected] = weight;
      denominator += weight;
    }
  } else {
    select_top4_nan(raw[0], raw[1], raw[2], raw[3], score[0], score[1], score[2], score[3], lane,
                    scratch);
#pragma unroll
    for (int selected = 0; selected < K; ++selected) {
      ids[selected] = int(scratch[selected]);
      weights[selected] = __uint_as_float(scratch[K + selected]);
      denominator += weights[selected];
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
    // The NaN selection's results: past the raw and score tables (the token
    // masks that later overlay this region are first written after the
    // producer barrier below).
    select_top4(raw, score, lane, ids, weights, reinterpret_cast<uint32_t *>(score_s + E));
    // The selection is warp-uniform: lane r < WORLD stores the copy of rank
    // a.rank ^ r (lane 0 this rank's own, GPU scope; the copies crossing
    // NVLink at system scope), all at once rather than one lane storing them
    // in turn. With the router split every other rank needs the record but a
    // group mate that routes the token itself, and only the token's first
    // router sends (not a rank routing it a second time); without the split
    // only the peer rank of the other group: every record slot is written
    // exactly once.
    uint32_t const packed = uint32_t(ids[0]) | (uint32_t(ids[1]) << 8) | (uint32_t(ids[2]) << 16) |
                            (uint32_t(ids[3]) << 24);
    uint32_t const w01 = route_weights_bf16x2(weights[0], weights[1]);
    uint32_t const w23 = route_weights_bf16x2(weights[2], weights[3]);
    uint32_t const parity = generation & 1u;
    int const q = a.rank & (GROUP_RANKS - 1);
    bool const sends =
        router_split(a)
            ? q < group_chunks(a) && !(lane < GROUP_RANKS && routes_token_of(a, q ^ lane, role))
            : lane == GROUP_RANKS;
    if (lane == 0)
      record_store(route_record(a, a.rank, parity, t), packed, w01, w23, generation);
    else if (lane < WORLD && sends)
      record_store_sys(route_record(a, a.rank ^ lane, parity, t), packed, w01, w23, generation);
  }
  // Group construction reuses the selection scratch.
  producer_sync();
}

// Adopt the route records of call token t into the CTA's tables.
// This group's records were written by this rank (GPU scope), the other
// group's by the peer rank over NVLink (system scope).
__device__ inline void adopt_routes(Args const &a, int t, uint32_t generation, bool local) {
  auto ids_s = smem_at<uint32_t>(kRouteIds);
  auto weights_s = smem_at<uint32_t>(kRouteWeights);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  uint8_t const *const p = route_record(a, a.rank, generation & 1u, t);
  uint4 id = local ? record_load(p) : record_load_sys(p);
  for (int spins = 0; id.w != generation; ++spins) {
    if (spins > 4)
      __nanosleep(32);
    id = local ? record_load(p) : record_load_sys(p);
  }
  ids_s[t] = id.x;
  weights_s[t * 2 + 0] = id.y;
  weights_s[t * 2 + 1] = id.z;
  // Expert e's token mask: 64-bit words kMaskWords e + w (tokens 64w..64w+63),
  // set through their 32-bit halves (native shared atomics; a 64-bit OR is a
  // compare-and-swap loop that serializes the tokens of a hot expert).
  unsigned *const halves = reinterpret_cast<unsigned *>(masks);
#pragma unroll
  for (int k = 0; k < K; ++k)
    atomicOr(halves + 2 * kMaskWords * ((id.x >> (8 * k)) & 255u) + (t >> 5), 1u << (t & 31));
}

// Every routed CTA adopts all route records and builds the same groups
// (identical within a rank; ranks number their groups independently). A
// token selects distinct experts, so one token mask per expert determines
// every group. Each expert's routes are ordered with this rank's
// group's tokens first (in token order), then the other group's, and split
// into groups of its split width (width_bucket of its route count: one N8
// group for at most eight routes, one N16 group for at most sixteen, else
// groups of at most 32); a group's MMA width is the bucket of its own size.
// Numbering = claim order (FC1 tickets, then FC2 tickets, both by group):
//   1. groups 0..p-1, the claim prefix: the first groups of the first p
//      experts the local tokens selected, those with one local route
//      first, then two, then more, experts ascending inside each count,
//      p = claim_prefix_of(n_cold, routed) (n_cold: the local experts; the
//      groups the first tickets of the routed CTAs cover: their first pages are
//      requested early). The local tokens are this group's tokens whose route
//      records this rank wrote itself (it selected them: no link crossing);
//   2. every other group, in an order common to all ranks: the experts by
//      route-count class (at least 5, 3-4, 2, 1 routes of the call), each
//      class ascending by expert, an expert's groups adjacent: their FC1
//      and FC2 tickets are adjacent too, so the passes over one expert's
//      weights run at the same time on different CTAs and share them in L2
//      instead of streaming them from HBM again.
// The prefix depends only on the local tokens' routes: it is published
// (kBarGroupsOwn) as soon as they are adopted, while the group mates' and
// the other group's records still cross the links. Producer warps run this;
// thread 0 publishes the tables (the CTA's early weight pages are requested
// once the prefix is published, kBarGroupsOwn).
// The claim prefix: the region-1 groups the first tickets of the `routed`
// CTAs cover.
__device__ __forceinline__ int claim_prefix_of(int n_cold, int routed) {
  return min(n_cold, (routed + kFc1Units - 1) / kFc1Units);
}
// The prefix takes the local experts coldest first: an expert that would
// split (more than kMaxWidth routes in the call) is rarely among the first,
// so its passes stay adjacent in the common order.
__device__ inline void build_groups(Args const &a, int ptid, int routed, uint32_t generation) {
  int const tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  auto ids_s = smem_at<uint32_t>(kRouteIds);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_expert = smem_at<uint8_t>(kGroupExpert);
  auto group_size = smem_at<uint8_t>(kGroupSize);
  auto group_routes = smem_at<uint16_t>(kGroupRoutes);
  auto route_group = smem_at<uint8_t>(kRouteGroup);
  auto group_first = smem_at<uint16_t>(kGroupFirst);
  auto group_width = smem_at<uint8_t>(kGroupN);
  auto local_bits = smem_at<uint32_t>(kLocalBits);
  // Only the call's words (tokens + 63) / 64 are set and read below.
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w)
    if (w < (tokens + 63) / 64)
      masks[kMaskWords * ptid + w] = 0ull;
  if (ptid < kMaxTokens / 32)
    local_bits[ptid] = 0u;
  producer_sync();
  // The local tokens: this group's tokens this rank selected (their records
  // are its own, GPU scope), or all of this group's tokens if it routes no
  // chunk.
  int const local_chunks = router_chunks(a);
  // Producer thread p adopts call tokens p and p + 128: the local ones before
  // the prefix is published, the others after it. The others' records cross
  // a link after the local ones are written, so they are not polled before
  // the prefix: a poll in flight when the last local record lands would hold
  // the producer barrier (and the early pages) for its round trip.
  constexpr int kAdoptTokens = kMaxTokens / kProducers;
  static_assert(kAdoptTokens * kProducers == kMaxTokens);
  bool other_pending[kAdoptTokens] = {};
#pragma unroll
  for (int j = 0; j < kAdoptTokens; ++j) {
    int const t = ptid + kProducers * j;
    bool const own_t = t >= first && t < last;
    bool const mine = own_t && routes_token(a, t - first);
    if (own_t && (mine || local_chunks == 0)) {
      // Written by this rank (GPU scope) unless a group mate routed the
      // token (system scope).
      adopt_routes(a, t, generation, mine);
      atomicOr(local_bits + (t >> 5), 1u << (t & 31));
    } else if (t < tokens) {
      other_pending[j] = true;
    }
  }
  producer_sync();
  // This group's tokens [first, last) as a kMaxTokens-bit mask; only the
  // call's `words` 64-bit words (tokens 0..64 words - 1) are ever set.
  int const words = (tokens + 63) / 64;
  auto below = [](int n, int word) -> unsigned long long {
    int const b = n - 64 * word;
    return b <= 0 ? 0ull : b >= 64 ? ~0ull : (1ull << b) - 1ull;
  };
  unsigned long long own_w[kMaskWords];
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w)
    own_w[w] = below(last, w) & ~below(first, w);
  int const e = ptid, lane = ptid & 31, warp = ptid / 32;
  // Every local token is adopted (the masks may hold other tokens too).
  int local_count = 0;
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w)
    if (w < words)
      local_count +=
          __popcll(masks[kMaskWords * e + w] &
                   (uint64_t(local_bits[2 * w]) | (uint64_t(local_bits[2 * w + 1]) << 32)));
  // Region 1 candidates: every expert the local tokens selected, the coldest
  // first (one local route, then two, then more), ascending inside a class,
  // so the claim prefix covers every routed CTA's first unit whenever the
  // local tokens selected enough experts (a request's tokens often share
  // experts), and prefers the experts least likely to need a wide group.
  bool const cold = local_count > 0;
  int cold_rank = 0, n_cold = 0;
  {
    // Region 1 ranks: one packed scan, one 8-bit field per local count class
    // (every count is at most E = 128).
    int const lclass = local_count <= 1 ? 0 : local_count == 2 ? 1 : 2;
    int const lpacked = cold ? 1 << (8 * lclass) : 0;
    int lscan = lpacked;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int const other = __shfl_up_sync(0xffffffffu, lscan, d);
      if (lane >= d)
        lscan += other;
    }
    auto ltotals = smem_at<int>(kScanTotals);
    if (lane == 31)
      ltotals[warp] = lscan;
    producer_sync();
    int lbefore = lscan - lpacked, lall = 0;
#pragma unroll
    for (int w = 0; w < kProducers / 32; ++w) {
      lbefore += w < warp ? ltotals[w] : 0;
      lall += ltotals[w];
    }
    int const n1 = lall & 0xff, n2 = (lall >> 8) & 0xff;
    n_cold = n1 + n2 + ((lall >> 16) & 0xff);
    cold_rank = ((lbefore >> (8 * lclass)) & 0xff) + (lclass > 0 ? n1 : 0) + (lclass > 1 ? n2 : 0);
    // Only the claim prefix keeps its region-1 numbering (groups 0..p-1, the
    // first units of the routed CTAs, requested early); every other group is
    // numbered by its claim position below.
    if (cold && cold_rank < claim_prefix_of(n_cold, routed))
      group_expert[cold_rank] = uint8_t(e);
    if (ptid == 0)
      *smem_at<int>(kOwnGroups) = n_cold;
    producer_sync();
    if (ptid == 0)
      arrive_bar(bar(kBarGroupsOwn));
  }
#pragma unroll
  for (int j = 0; j < kAdoptTokens; ++j)
    if (other_pending[j])
      adopt_routes(a, ptid + kProducers * j, generation, false);
  producer_sync();
  // The token masks are final (no later write): the epilogue warps stage the
  // CTA's first unit from them while the group tables are built.
  if (ptid == 0)
    arrive_bar(bar(kBarMasks));
  // Expert e's route count, and its own-group and other-group counts before
  // each mask word (for the route slots below: one word per route).
  int count = 0, own_count = 0;
  uint32_t own_pre = 0, other_pre = 0;
#pragma unroll
  for (int w = 0; w < kMaskWords; ++w)
    if (w < words) {
      unsigned long long const m = masks[kMaskWords * e + w];
      own_pre |= uint32_t(own_count) << (8 * w);
      other_pre |= uint32_t(count - own_count) << (8 * w);
      count += __popcll(m);
      own_count += __popcll(m & own_w[w]);
    }
  smem_at<uint2>(kExpertPrefix)[e] = make_uint2(own_pre, other_pre);
  smem_at<uint32_t>(kExpertCounts)[e] = uint32_t(own_count) | (uint32_t(count) << 16);
  int const width = width_bucket(count);
  int const splits = (count + width - 1) / width;
  // Groups are numbered by claim position. The first p = claim_prefix_of(n_cold, routed) are
  // the region-1 prefix (the first cold local experts, the routed CTAs'
  // first units, requested early); every other group follows in one order
  // common to all eight ranks (it depends on the call's route counts only):
  // the experts by route-count class (at least 5, 3-4, 2, 1 routes), each
  // class ascending by expert, an expert's groups adjacent (its splits in
  // order). A combine segment completes once its token's four routes have
  // completed on every rank: with a common order the ranks of both
  // data-parallel groups complete it at about the same time, and the units
  // left for the end of the stream are those of the experts with the fewest
  // routes, on which the fewest segments wait. The FC2 tickets follow the
  // FC1 order, so every FC2 unit trails its group's FC1 units.
  // One packed scan, one 8-bit field per class (every sum is at most
  // kMaxGroups < 256).
  int const p = claim_prefix_of(n_cold, routed);
  bool const in_prefix = cold && cold_rank < p;
  int const order_class = count >= 5 ? 0 : count >= 3 ? 1 : count >= 2 ? 2 : 3;
  int const packed = (splits - (in_prefix ? 1 : 0)) << (8 * order_class);
  int scan = packed;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int const other = __shfl_up_sync(0xffffffffu, scan, d);
    if (lane >= d)
      scan += other;
  }
  auto totals = smem_at<int>(kScanTotals);
  if (lane == 31)
    totals[warp] = scan;
  producer_sync();
  int before = scan - packed, all = 0;
#pragma unroll
  for (int w = 0; w < kProducers / 32; ++w) {
    before += w < warp ? totals[w] : 0;
    all += totals[w];
  }
  // Group of split s of this expert: a prefix expert's split 0 is its
  // region-1 group, its further splits and every split of the others follow
  // the prefix in the common order (the classes in order, then the experts
  // before this one in its class).
  int base = p + ((before >> (8 * order_class)) & 0xff), total = p;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    int const n = (all >> (8 * c)) & 0xff;
    base += c < order_class ? n : 0;
    total += n;
  }
  auto group_of = [&](int split) {
    return in_prefix ? (split == 0 ? cold_rank : base + split - 1) : base + split;
  };
  auto expert_group0 = smem_at<uint8_t>(kExpertGroup0);
  auto expert_groupn = smem_at<uint8_t>(kExpertGroupN);
  expert_group0[e] = uint8_t(group_of(0));
  expert_groupn[e] = uint8_t(in_prefix ? base - 1 : base);
  for (int split = 0; split < splits; ++split) {
    int const g = group_of(split);
    group_expert[g] = uint8_t(e);
    int const size = min(width, count - split * width);
    group_size[g] = uint8_t(size);
    group_width[g] = uint8_t(width_bucket(size));
  }
  if (ptid == kProducers - 1)
    *smem_at<int>(kGroupTotal) = total;
  producer_sync();
  // The tables are complete: producer warps 0-1 (the TMA producer and the MMA
  // issuer, which read no route slot) leave for stage 2; warps 2-3 fill the
  // route slots below and publish kBarGroups.
  if (ptid == 0)
    arrive_bar(bar(kBarTables));
  if (ptid < kProducers / 2)
    return;
  int const sptid = ptid - kProducers / 2, swarp = warp - kProducers / 64;
  auto slot_sync = [] { asm volatile("bar.sync 11,64;" ::: "memory"); };
  // Packed route slots: group g's first slot is the sum of the sizes of the
  // groups before it (one scan over group quads: thread p of warps 2-3 holds
  // groups 4p..4p+3, so no group is left to a serial pass).
  static_assert(2 * kProducers >= kMaxGroups);
  {
    int const groups = *smem_at<int>(kGroupTotal);
    int s[4], size = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const g = 4 * sptid + i;
      s[i] = g < groups ? int(group_size[g]) : 0;
      size += s[i];
    }
    int run = size;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int const other = __shfl_up_sync(0xffffffffu, run, d);
      if (lane >= d)
        run += other;
    }
    // The table scan's totals are dead (every producer read them before the
    // barrier above).
    if (lane == 31)
      totals[swarp] = run;
    slot_sync();
    int first = run - size + (swarp > 0 ? totals[0] : 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const g = 4 * sptid + i;
      if (g < groups)
        group_first[g] = uint16_t(first);
      first += s[i];
    }
  }
  slot_sync();
  // Every route takes its slot directly (not one expert's routes in a serial
  // chain per thread): an expert's routes are ordered this group's tokens
  // first, then the other group's, each in token order, so route (t, k)
  // is number n = the expert's routes from tokens ordered before t.
  // The expert's counts over the words before t's come from its prefixes;
  // only t's own word is counted here.
  auto prefix = smem_at<uint2>(kExpertPrefix);
  auto counts = smem_at<uint32_t>(kExpertCounts);
  for (int r = sptid; r < tokens * K; r += kProducers / 2) {
    int const t = r / K, k = r % K;
    int const ex = int((ids_s[t] >> (8 * k)) & 255u);
    bool const own_t = t >= first && t < last;
    int const v = t >> 6;
    unsigned long long const m = masks[kMaskWords * ex + v];
    unsigned long long const b = (1ull << (t & 63)) - 1ull;
    unsigned long long const own_v = below(last, v) & ~below(first, v);
    uint2 const pre = prefix[ex];
    uint32_t const cnt = counts[ex];
    int const all_n = int(cnt >> 16), own_n = int(cnt & 0xffffu);
    int const n = own_t ? int((pre.x >> (8 * v)) & 255u) + __popcll(m & own_v & b)
                        : own_n + int((pre.y >> (8 * v)) & 255u) + __popcll(m & ~own_v & b);
    int const w = width_bucket(all_n), split = n / w;
    int const g = split == 0 ? int(expert_group0[ex]) : int(expert_groupn[ex]) + split;
    group_routes[group_first[g] + n % w] = uint16_t(r);
    route_group[r] = uint8_t(g);
  }
  slot_sync();
  if (sptid == 0)
    arrive_bar(bar(kBarGroups));
}
__device__ __forceinline__ int group_total() { return *smem_at<int>(kGroupTotal); }
__device__ __forceinline__ int own_groups() { return *smem_at<int>(kOwnGroups); }
__device__ __forceinline__ int group_expert(int g) { return smem_at<uint8_t>(kGroupExpert)[g]; }
__device__ __forceinline__ int group_size(int g) { return smem_at<uint8_t>(kGroupSize)[g]; }
// MMA width of group g: 8, 16 or 32 columns.
__device__ __forceinline__ int group_n(int g) { return smem_at<uint8_t>(kGroupN)[g]; }
__device__ __forceinline__ int group_route(int g, int n) {
  return smem_at<uint16_t>(kGroupRoutes)[smem_at<uint16_t>(kGroupFirst)[g] + n];
}
// Group of route r = t*4 + k.
__device__ __forceinline__ int route_group(int r) { return smem_at<uint8_t>(kRouteGroup)[r]; }
__device__ __forceinline__ float route_weight_of(int t, int k) {
  uint32_t const w = smem_at<uint32_t>(kRouteWeights)[t * 2 + (k >> 1)];
  return __uint_as_float((k & 1) ? (w & 0xffff0000u) : (w << 16));
}
} // namespace mega_moe_b5_16::kernels
