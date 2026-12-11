#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/common/numeric.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b3_4::kernels {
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
// warps store each chunk's BF16 token codes (16 bytes per K) in a buffer,
// which the consumer warps expand into exact FP32 operand pairs and reduce
// with the b1 kernel's FP32 order: sequential K per lane, the kq
// pair tree within a warp, then warp order. The first three chunks are loaded
// before the CTA's entry barrier; a pass reduces up to three chunks (each
// accumulator keeps its own sequence), so a group of three chunks takes a
// single pass.
constexpr int kRouterPartialChunk = 8 * 128; // floats: [warp][expert][token]
// Thread 0 arms the two weight-page barriers right after their initialization;
// request l (0..31) then fetches row l % 16 of page l / 16. A warp issues its
// lanes' bulk copies one after another, so the 32 requests are spread over
// the eight consumer warps (four each): nothing else precedes these pages.
__device__ inline void router_weights_arm() {
  expect_bytes(bar(kBarRouterPage), 16 * kRouterK * 4);
  expect_bytes(bar(kBarRouterPage + 8), 16 * kRouterK * 4);
}
__device__ inline void router_weights(Args const &a, int job, int request) {
  uint8_t *const smem = dynamic_smem();
  int const tile = job / kRouterSplits, split = job % kRouterSplits;
  int const stage = request / 16, row = request % 16;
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
  int const buffer = chunk % kRouterBuffers;
  if (chunk >= kRouterBuffers)
    wait_bar(bar(kBarXFree + buffer * 8), ((chunk / kRouterBuffers) - 1) & 1);
  int const stage = ptid / 64, kk0 = 4 * (ptid % 64);
  uint8_t *const xs = smem + kRouterX + buffer * kRouterXBuffer + stage * kRouterK * 16;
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
    arrive_bar(bar(kBarXFull + buffer * 8));
}
__device__ __forceinline__ int router_chunks(Args const &a) {
  int const own = own_group(a);
  return (group_end(a, own) - group_begin(a, own)) / kChunk;
}
// Called before the entry barrier: the words of the first three chunks (one
// per router buffer, so a group of three chunks needs no load after it).
constexpr int kRouterPreload = kRouterBuffers;
// The loads are unconditional (a chunk beyond the group reloads its last
// chunk, never stored), so all of them are in flight at once: one round trip
// instead of one per chunk.
__device__ inline void router_preload(Args const &a, int job, int ptid,
                                      RouterWords (&x)[kRouterPreload]) {
  int const chunks = router_chunks(a);
#pragma unroll
  for (int c = 0; c < kRouterPreload; ++c)
    router_load_chunk(a, job, ptid, min(c, chunks - 1), x[c]);
}
__device__ inline void router_produce(Args const &a, int job, int ptid,
                                      RouterWords const (&x)[kRouterPreload]) {
  int const chunks = router_chunks(a);
#pragma unroll
  for (int c = 0; c < kRouterPreload; ++c)
    if (c < chunks)
      router_store_chunk(ptid, c, x[c]);
  for (int chunk = kRouterPreload; chunk < chunks; ++chunk) {
    RouterWords y;
    router_load_chunk(a, job, ptid, chunk, y);
    router_store_chunk(ptid, chunk, y);
  }
}

// The FFMA2 stream of consumer warp `warp` (stage warp / 4, K 64 (warp & 3)
// .. +63 of the stage's page) over the chunks in token buffers buffers[]:
// lane (kq, eg, tg) = kq + 4 eg + 16 tg holds acc[c][2i + p] (chunk c,
// expert eg + 4i, token pair (4tg + 2p, 4tg + 2p + 1)), which accumulates
// its sixteen K steps kbase + kq + 4j in increasing order. Every (expert,
// token) sum runs exactly the single-chunk instruction sequence of any other
// lane assignment, whichever warp executes it; four experts and four tokens
// per lane cut the shared-memory wavefronts per K step (four conflict-free
// weight words and one 8-byte token load per chunk) and the token code
// expansions per FMA.
// The low BF16 code of a pair as its exact FP32 bits (code << 16), by byte
// permutation: an ALU-pipe instruction (a 16-bit shift compiles to an IMAD,
// which takes FMA-pipe issue cycles from the FFMA2 stream the pass is bound by).
__device__ __forceinline__ uint32_t bf16_lo_bits(uint32_t x) {
  uint32_t r;
  asm("prmt.b32 %0, %1, 0, 0x1054;" : "=r"(r) : "r"(x));
  return r;
}
template <int NC>
__device__ __forceinline__ void router_fma(int warp, int lane, int const (&buffers)[NC],
                                           uint64_t (&acc)[NC][8]) {
  uint8_t *const smem = dynamic_smem();
  int const kq = lane & 3, eg = (lane >> 2) & 3, tg = lane >> 4;
  int const stage = warp / 4, kbase = (warp & 3) * 64;
  float const *const wp =
      reinterpret_cast<float const *>(smem + kRing + stage * kRouterWeightPage) +
      eg * kRouterStride + kbase + kq;
  uint8_t const *xp[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c)
    xp[c] = smem + kRouterX + buffers[c] * kRouterXBuffer + stage * kRouterK * 16 +
            (kbase + kq) * 16 + tg * 8;
#pragma unroll
  for (int c = 0; c < NC; ++c)
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[c][i] = 0;
#pragma unroll 4
  for (int j = 0; j < 16; ++j) {
    uint64_t wv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t const b = __float_as_uint(wp[4 * i * kRouterStride + 4 * j]);
      wv[i] = uint64_t(b) | (uint64_t(b) << 32);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      // The exact FP32 values of the BF16 pairs (t0,t1),(t2,t3) of tokens
      // 4tg..4tg+3.
      uint2 const v = *reinterpret_cast<uint2 const *>(xp[c] + j * 64);
      uint64_t const xv[2] = {uint64_t(bf16_lo_bits(v.x)) | (uint64_t(v.x & 0xffff0000u) << 32),
                              uint64_t(bf16_lo_bits(v.y)) | (uint64_t(v.y & 0xffff0000u) << 32)};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int p = 0; p < 2; ++p)
          asm("fma.rn.f32x2 %0,%1,%2,%0;" : "+l"(acc[c][2 * i + p]) : "l"(wv[i]), "l"(xv[p]));
    }
  }
}
// The kq pair tree (p0 + p1) + (p2 + p3) of one chunk's accumulators as a
// transposing exchange: each level sends only the half of the sums the lane
// does not keep (12 shuffles per chunk), so lane kq ends with the sums of
// expert eg + 4 (2 (kq & 1) + (kq >> 1)), tokens 4tg..4tg+3. An operand pair
// may arrive swapped, which IEEE addition does not see. Warp `warp`'s
// partials go to partial slot `slot`.
__device__ __forceinline__ void router_partials(int warp, int lane, int slot,
                                                uint64_t const (&acc)[8]) {
  float *const partials = reinterpret_cast<float *>(dynamic_smem() + kRouterPartials);
  int const kq = lane & 3, eg = (lane >> 2) & 3, tg = lane >> 4;
  auto exchange = [](uint64_t send, uint64_t keep, int distance) {
    uint32_t const lo = __shfl_xor_sync(0xffffffffu, uint32_t(send), distance);
    uint32_t const hi = __shfl_xor_sync(0xffffffffu, uint32_t(send >> 32), distance);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(keep) : "l"(uint64_t(lo) | (uint64_t(hi) << 32)));
    return keep;
  };
  bool const odd = (kq & 1) != 0, high = (kq & 2) != 0;
  int const expert = eg + 4 * (2 * (kq & 1) + (kq >> 1));
  uint64_t pair[4], quad[2];
#pragma unroll
  for (int m = 0; m < 4; ++m)
    pair[m] = exchange(odd ? acc[m] : acc[4 + m], odd ? acc[4 + m] : acc[m], 1);
#pragma unroll
  for (int n = 0; n < 2; ++n)
    quad[n] = exchange(high ? pair[n] : pair[2 + n], high ? pair[2 + n] : pair[n], 2);
  *reinterpret_cast<uint4 *>(partials + slot * kRouterPartialChunk + warp * 128 + expert * 8 +
                             4 * tg) = make_uint4(uint32_t(quad[0]), uint32_t(quad[0] >> 32),
                                                  uint32_t(quad[1]), uint32_t(quad[1] >> 32));
}
// One reduction pass over NC consecutive chunks chunk0.. computed by the
// consumer warps.
template <int NC>
__device__ __forceinline__ void router_pass(Args const &a, int job, int tid, uint32_t generation,
                                            int first, int chunk0) {
  int const warp = tid / 32, lane = tid & 31;
  float *const partials = reinterpret_cast<float *>(dynamic_smem() + kRouterPartials);
  int buffers[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    int const chunk = chunk0 + c;
    buffers[c] = chunk % kRouterBuffers;
    wait_bar(bar(kBarXFull + buffers[c] * 8), (chunk / kRouterBuffers) & 1);
  }
  uint64_t acc[NC][8];
  router_fma<NC>(warp, lane, buffers, acc);
  // The token buffers may be refilled as soon as every consumer warp has
  // read them.
  __syncwarp();
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < NC; ++c)
      arrive_bar(bar(kBarXFree + buffers[c] * 8));
  }
#pragma unroll
  for (int c = 0; c < NC; ++c)
    router_partials(warp, lane, c, acc[c]);
  // The consumer barrier orders every consumer warp's partials.
  consumer_sync();
#pragma unroll
  for (int index = tid; index < 128 * NC; index += kConsumers) {
    int const c = index / 128, e = (index & 127) / 8, t = index & 7;
    float const *const part = partials + c * kRouterPartialChunk;
    float logit = part[e * 8 + t];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      logit += part[w * 128 + e * 8 + t];
    router_record_store(
        router_records(a) +
            (size_t(job % kRouterSplits) * kMaxTokens + first + (chunk0 + c) * kChunk + t) * E +
            (job / kRouterSplits) * 16 + e,
        __float_as_uint(logit), generation);
  }
  consumer_sync();
}

__device__ inline void router_consume(Args const &a, int job, int tid, uint32_t generation) {
  int const warp = tid / 32, stage = warp / 4;
  int const own = own_group(a), first = group_begin(a, own);
  int const chunks = (group_end(a, own) - first) / kChunk;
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
  // A group holds at most four chunks: only the first pass has three. The
  // consumer warps reduce all of a pass's chunks themselves: producer warps
  // computing a chunk would re-read the weight words (more shared-memory
  // wavefronts) on the same schedulers, which the pass is bound by.
  static_assert(kMaxGroupTokens / kChunk <= kRouterBuffers + 1);
  for (int chunk = 0; chunk < chunks; chunk += kRouterBuffers) {
    int const left = chunks - chunk;
    if (left >= 3)
      router_pass<3>(a, job, tid, generation, first, chunk);
    else if (left == 2)
      router_pass<2>(a, job, tid, generation, first, chunk);
    else
      router_pass<1>(a, job, tid, generation, first, chunk);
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
// One warp's top-4 selection over 128 experts (four per lane) with the
// b1 kernel's exact tie, NaN and normalization rules.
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
      ids[selected] = winner;
      weights[selected] = weight;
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
// only use, so the record carries exactly the values it uses. A record of the
// other group's token is stored by each of that group's four ranks (identical
// bytes; the parity argument of the combine holds per sender).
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
  // Two request batches are in flight, issued a fraction of a round trip
  // apart, and each is re-issued as soon as it has been checked, so the
  // split partials are read twice per poll period.
  auto poll = [&](uint64_t(&value)[kRouterSplits]) {
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      if (pending & (1u << split))
        value[split] = router_record_load(records + size_t(split) * kMaxTokens * E);
  };
  auto take = [&](uint64_t const(&value)[kRouterSplits]) {
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      if ((pending & (1u << split)) && uint32_t(value[split] >> 32) == generation) {
        part[split] = __uint_as_float(uint32_t(value[split]));
        pending &= ~(1u << split);
      }
  };
  uint64_t first[kRouterSplits], second[kRouterSplits];
  poll(first);
  // About half a round trip apart, so the batches' reads reach the records'
  // lines evenly spaced.
  __nanosleep(288);
  poll(second);
  for (;;) {
    take(first);
    if (!pending)
      break;
    poll(first);
    take(second);
    if (!pending)
      break;
    poll(second);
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
    // The selection is warp-uniform. Lane 0 stores this rank's copy (GPU
    // scope, read only by this rank's CTAs: it gates the own-first groups and
    // the early pages); lanes 1-4 store the copies of all four ranks of the
    // other group (system scope, NVLink). Every rank of this group computes
    // the same record, so each receiver's slot is written by four senders
    // with identical bytes and adopted at the first arrival: a receiver's
    // groups do not wait on one particular (possibly the slowest) sender.
    if (lane <= GROUP_RANKS) {
      uint32_t const packed = uint32_t(ids[0]) | (uint32_t(ids[1]) << 8) |
                              (uint32_t(ids[2]) << 16) | (uint32_t(ids[3]) << 24);
      uint32_t const w01 = route_weights_bf16x2(weights[0], weights[1]);
      uint32_t const w23 = route_weights_bf16x2(weights[2], weights[3]);
      uint32_t const parity = generation & 1u;
      if (lane == 0)
        record_store(route_record(a, a.rank, parity, t), packed, w01, w23, generation);
      else
        record_store_sys(route_record(a, (own_group(a) ^ 1) * GROUP_RANKS + lane - 1, parity, t),
                         packed, w01, w23, generation);
    }
  }
  // Group construction reuses the selection scratch.
  producer_sync();
}

// Adopt the route records of call token t into the CTA's tables.
// This group's records were written by this rank (GPU scope), the other
// group's by the four ranks of that group over NVLink (system scope, the
// first arrival is adopted). With `once`, a single
// attempt is made and false returned if the record is missing.
__device__ inline bool adopt_routes(Args const &a, int t, uint32_t generation, bool local,
                                    bool once = false, int mask_base = kExpertMask) {
  auto ids_s = smem_at<uint32_t>(kRouteIds);
  auto weights_s = smem_at<float>(kRouteWeights);
  auto masks = smem_at<unsigned long long>(mask_base);
  uint8_t const *const p = route_record(a, a.rank, generation & 1u, t);
  auto load = [&]() { return local ? record_load(p) : record_load_sys(p); };
  uint4 id = load();
  if (id.w != generation) {
    if (once)
      return false;
    // Four requests in flight, about a quarter of a round trip apart, each
    // re-issued as soon as it has been checked: a read reaches the record's
    // line every quarter round trip.
    uint4 v0 = load();
    __nanosleep(128);
    uint4 v1 = load();
    __nanosleep(128);
    uint4 v2 = load();
    __nanosleep(128);
    uint4 v3 = load();
    for (;;) {
      if (v0.w == generation) {
        id = v0;
        break;
      }
      v0 = load();
      if (v1.w == generation) {
        id = v1;
        break;
      }
      v1 = load();
      if (v2.w == generation) {
        id = v2;
        break;
      }
      v2 = load();
      if (v3.w == generation) {
        id = v3;
        break;
      }
      v3 = load();
    }
  }
  ids_s[t] = id.x;
  weights_s[t * 4 + 0] = __uint_as_float(id.y << 16);
  weights_s[t * 4 + 1] = __uint_as_float(id.y & 0xffff0000u);
  weights_s[t * 4 + 2] = __uint_as_float(id.z << 16);
  weights_s[t * 4 + 3] = __uint_as_float(id.z & 0xffff0000u);
  // Token t's bit lives in one 32-bit half of each expert's 64-bit mask: a
  // native 32-bit shared-memory OR (a 64-bit atomicOr compiles to a
  // compare-and-swap loop that serializes the tokens sharing an expert).
#pragma unroll
  for (int k = 0; k < K; ++k)
    atomicOr(reinterpret_cast<unsigned int *>(masks + ((id.x >> (8 * k)) & 255u)) + (t >> 5),
             1u << (t & 31));
  return true;
}

// Every routed CTA adopts all route records and builds the same groups
// (identical within a rank; ranks number their groups independently). A
// token selects distinct experts, so one 64-bit token mask per expert
// determines every group. Each expert's routes are ordered with this rank's
// group's tokens first (in token order), then the other group's, and split
// into groups of at most eight. Own-first numbering: groups 0..n_own-1 are
// the first groups of the n_own experts this rank's group selected, experts
// ascending; the remaining groups (further groups of those experts, and the
// experts only the other group selected) follow, experts ascending. Every
// producer thread calls own_ready(n_own) as soon as this group's route records
// are adopted and the own-first groups are in shared memory (the CTA's early
// weight pages are requested there), while the other group's records still
// cross from rank ^ GROUP_RANKS. Producer warps run this; thread 0 publishes
// the tables.
template <class OwnReady>
__device__ inline void build_groups(Args const &a, int ptid, uint32_t generation, bool warm,
                                    OwnReady const &own_ready) {
  int const tokens = a.tokens, own = own_group(a);
  int const first = group_begin(a, own), last = group_end(a, own);
  bool const own_token = ptid >= first && ptid < last;
  auto ids_s = smem_at<uint32_t>(kRouteIds);
  auto masks = smem_at<unsigned long long>(kExpertMask);
  auto group_expert = smem_at<uint16_t>(kGroupExpert);
  auto group_size = smem_at<uint16_t>(kGroupSize);
  auto group_routes = smem_at<uint16_t>(kGroupRoutes);
  auto route_slot = smem_at<uint16_t>(kRouteGroup);
  // Two passes of one loop body (never unrolled): pass 0 runs the group
  // construction code on empty token masks while the routes are still being
  // determined (no polls, no barrier arrivals, no route slots: it only warms
  // the instruction cache, and every table it writes is rewritten by pass 1
  // before own_ready reads them and kBarGroups publishes them); pass 1 builds the
  // groups. On a router CTA both passes run after its router passes retired
  // (the caller waits), so pass 0 never competes with the router. A CTA that
  // has just selected routes (warm = false; its records may already be
  // crossing) builds at once.
#pragma unroll 1
  for (int pass = warm ? 0 : 1; pass < 2; ++pass) {
    bool const build = pass != 0;
    masks[ptid] = 0ull;
    producer_sync();
    // Only this group's records gate the own-first groups (and the CTA's
    // early pages): no producer thread polls the other group's records (a
    // poller would reach the barrier below only after its in-flight load
    // returned, delaying the own-first groups). Consumer warps 4-5 adopt
    // them concurrently (peer_adopt), as soon as each crosses NVLink.
    if (build && own_token)
      adopt_routes(a, ptid, generation, true);
    producer_sync();
    unsigned long long const own_bits =
        (last >= 64 ? ~0ull : (1ull << last) - 1ull) & ~((1ull << first) - 1ull);
    int const e = ptid, lane = ptid & 31, warp = ptid / 32;
    bool const is_own = (masks[e] & own_bits) != 0ull;
    int own_rank = 0, n_own = 0;
    {
      uint32_t const ballot = __ballot_sync(0xffffffffu, is_own);
      auto ballots = smem_at<uint32_t>(kOwnBallot);
      if (lane == 0)
        ballots[warp] = ballot;
      producer_sync();
      own_rank = __popc(ballot & ((1u << lane) - 1u));
#pragma unroll
      for (int w = 0; w < kProducers / 32; ++w) {
        int const c = __popc(ballots[w]);
        own_rank += w < warp ? c : 0;
        n_own += c;
      }
      if (is_own)
        group_expert[own_rank] = uint16_t(e);
      if (ptid == 0)
        *smem_at<int>(kOwnGroups) = n_own;
      producer_sync();
      if (build)
        own_ready(n_own);
    }
    if (build) {
      // The other group's routes (adopted by consumer warps 4-5) join the
      // expert masks.
      wait_bar(bar(kBarPeerAdopted), 0);
      masks[ptid] |= smem_at<unsigned long long>(kPeerMasks)[ptid];
    }
    producer_sync();
    unsigned long long const mask = masks[e];
    int const count = __popcll(mask), splits = (count + kChunk - 1) / kChunk;
    int const extra = splits - (is_own ? 1 : 0);
    int scan = extra;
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
    int base = n_own + scan - extra;
    for (int w = 0; w < warp; ++w)
      base += totals[w];
    // Group of split s of this expert.
    auto group_of = [&](int split) {
      return is_own ? (split == 0 ? own_rank : base + split - 1) : base + split;
    };
    auto expert_group0 = smem_at<uint16_t>(kExpertGroup0);
    auto expert_groupn = smem_at<uint16_t>(kExpertGroupN);
    expert_group0[e] = uint16_t(group_of(0));
    expert_groupn[e] = uint16_t(is_own ? base - 1 : base);
    for (int split = 0; split < splits; ++split) {
      int const g = group_of(split);
      group_expert[g] = uint16_t(e);
      group_size[g] = uint16_t(min(kChunk, count - split * kChunk));
    }
    if (ptid == kProducers - 1)
      *smem_at<int>(kGroupTotal) = base + extra;
    producer_sync();
    // Every route takes its slot directly (not one expert's routes in a
    // serial chain per thread): an expert's routes are ordered this group's
    // tokens first, then the other group's, each in token order, so route
    // (t, k) is number n = the expert's routes from tokens ordered before t.
    // (Pass 0 has no adopted route.)
    if (build) {
      for (int r = ptid; r < tokens * K; r += kProducers) {
        int const t = r / K, k = r % K;
        int const ex = int((ids_s[t] >> (8 * k)) & 255u);
        unsigned long long const m = masks[ex], before = (1ull << t) - 1ull;
        int const n = ((own_bits >> t) & 1ull)
                          ? __popcll(m & own_bits & before)
                          : __popcll(m & own_bits) + __popcll(m & ~own_bits & before);
        int const split = n / kChunk;
        int const g = split == 0 ? int(expert_group0[ex]) : int(expert_groupn[ex]) + split;
        int const slot = g * kChunk + n % kChunk;
        group_routes[slot] = uint16_t(r);
        route_slot[r] = uint16_t(slot);
      }
    }
    producer_sync();
    if (build && ptid == 0)
      arrive_bar(bar(kBarGroups));
  }
}
// Consumer warps 4-5 (64 threads, i = 0..63) adopt the other group's route
// records into kPeerMasks while the producer warps adopt this group's and
// publish the own-first groups; every thread then arrives on
// kBarPeerAdopted, which pass 1 of build_groups awaits.
__device__ inline void peer_adopt(Args const &a, int i, uint32_t generation) {
  auto peer_masks = smem_at<unsigned long long>(kPeerMasks);
  for (int e = i; e < E; e += 64)
    peer_masks[e] = 0ull;
  asm volatile("bar.sync 10, 64;" ::: "memory");
  int const peer = own_group(a) ^ 1, t = group_begin(a, peer) + i;
  if (t < group_end(a, peer))
    adopt_routes(a, t, generation, false, false, kPeerMasks);
  arrive_bar(bar(kBarPeerAdopted));
}
__device__ __forceinline__ int group_total() { return *smem_at<int>(kGroupTotal); }
__device__ __forceinline__ int own_groups() { return *smem_at<int>(kOwnGroups); }
__device__ __forceinline__ int group_expert(int g) { return smem_at<uint16_t>(kGroupExpert)[g]; }
__device__ __forceinline__ int group_size(int g) { return smem_at<uint16_t>(kGroupSize)[g]; }
__device__ __forceinline__ int group_route(int g, int n) {
  return smem_at<uint16_t>(kGroupRoutes)[g * kChunk + n];
}
// Group slot (g*8 + n) of route r = t*4 + k.
__device__ __forceinline__ int route_slot(int r) { return smem_at<uint16_t>(kRouteGroup)[r]; }
__device__ __forceinline__ float route_weight_of(int t, int k) {
  return smem_at<float>(kRouteWeights)[t * 4 + k];
}
} // namespace mega_moe_b3_4::kernels
