#pragma once
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b2::kernels {
// Router: each group routes its own request. Rank g = rank % GROUP_RANKS of
// group G computes the complete FP32 logits of experts [32g, 32g + 32) for
// request G's eight tokens: routed CTA j owns expert 32g + j / 4 and the token
// pair 2(j % 4), 2(j % 4) + 1 over all of K, in the fixed arithmetic order of
// the twelve-split form (per K512 split s and K64 slice w: four sequential FMA
// chains over K positions kq + 4i, the kq pair tree, the slice partials in
// slice order, then the split sums in split order from zero). Every logit
// travels as half of one single-copy-atomic 16-byte record {logit of the
// pair's first token, logit of its second token, epoch, epoch}, pushed into
// the arena of all eight ranks (itself included), laid out
// [parity][token pair (4 per request, call order)][expert]. Each record has
// exactly one writer per call; parity double buffering by the call
// generation, as for the entry gather records. The epoch tag is the
// readiness proof, so jobs publish without a release fence.
constexpr int kRouterPairs = T / 2;
constexpr size_t kRouterRemote = size_t(9) << 20;
constexpr size_t kRouterRemoteParityBytes = size_t(kRouterPairs) * E * 16;
static_assert(kRouterRemote + 2 * kRouterRemoteParityBytes <= (size_t(10) << 20));
static_assert(kRouterJobs == (E / GROUP_RANKS) * (Q / 2) && kRouterJobs == kRouted);
// One-shot CTA barrier: this CTA's router job has finished reading its
// entry-staged operands, which the first FC1 slots overlay.
constexpr int kRouterRetired = 800;
static_assert(kRouterBar + 2 * 8 <= kRouterRetired && kRouterRetired + 8 <= 832);
// Router staging at the ring: the expert's FP32 weight row, then the token
// pair's two BF16 rows, then the slice partials ({first, second token} per
// K64 slice, split s and slice w at index 8s + w). The operands arrive as
// four K1536 chunks (three splits each), one transaction barrier per chunk,
// so a warp's chains start as soon as its chunk has landed.
constexpr int kRouterSlices = H / 64, kRouterChunks = 4, kRouterChunkK = H / kRouterChunks;
constexpr int kRouterW = kRingOffset;
constexpr int kRouterX = kRouterW + H * 4;
constexpr int kRouterPartials = kRouterX + 2 * H * 2;
static_assert(kRouterSlices == 8 * kRouterSplits && kRouterX % 128 == 0 &&
              kRouterPartials % 16 == 0);
static_assert(kRouterPartials + kRouterSlices * 8 <= kRingOffset + 2 * kSlotBytes);
static_assert(kRouterChunkK % 64 == 0 && (kRouterChunkK / 64) % 8 == 0);
// Chunk barrier c: kRouterBar + 8c for c < 2, kRouterBar + 8c + 16 for c >= 2
// (past kRouterRetired).
__device__ __forceinline__ uint32_t router_chunk_bar(uint8_t *smem, int chunk) {
  return smem_address(smem + kRouterBar + 8 * chunk + (chunk >= 2 ? 16 : 0));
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
// Entry gather record (t, c) of the receiver's arena: BF16 columns 4c..4c+3
// of row t of the sender's group's request.
__device__ __forceinline__ void *gather_record(Args const &a, int receiver, uint32_t parity, int t,
                                               int record) {
  return arena(a, receiver) + kGatherRecv + size_t(parity) * kGatherParityBytes +
         (size_t(t) * kGatherRecords + size_t(record)) * kGatherRecBytes;
}
// Routed entry gather: the routed FC1 input of the other group's request,
// quantized by its owners with the routed NVFP4 rule (routed_quant8, the same
// function the receiving CTAs apply to their own group's rows, so the codes
// are bitwise the receiver's own quantization). One single-copy-atomic
// 16-byte record per 16-value scale group g of request row t: {codes of K
// positions 16g..16g+7, codes of 16g+8..16g+15, scale code, epoch}, laid out
// [parity][row][group] in the receiver's arena, parity double buffered by the
// call generation like the BF16 gather records.
constexpr size_t kRoutedGatherRecv = (size_t(13) << 20) + (size_t(512) << 10);
constexpr int kRoutedGatherGroups = H / 16;
constexpr size_t kRoutedGatherParityBytes = size_t(Q) * kRoutedGatherGroups * 16;
static_assert(kGatherRecv + 2 * kGatherParityBytes <= kRoutedGatherRecv &&
              kRoutedGatherRecv + 2 * kRoutedGatherParityBytes <= (size_t(14) << 20));
__device__ __forceinline__ void *routed_gather_record(Args const &a, int receiver, uint32_t parity,
                                                      int t, int group) {
  return arena(a, receiver) + kRoutedGatherRecv + size_t(parity) * kRoutedGatherParityBytes +
         (size_t(t) * kRoutedGatherGroups + size_t(group)) * 16;
}
// Poll the n gather records of this call at the given (token, record) pairs:
// all pending loads issue before any tag is inspected, and only this call's
// generation is adopted.
template <int N>
__device__ __forceinline__ void gather_adopt(Args const &a, uint32_t epoch, int const (&t)[N],
                                             int const (&record)[N], uint2 (&value)[N]) {
  uint32_t const parity = epoch & 1u;
  unsigned pending = (1u << N) - 1u;
  int spins = 0;
  while (pending) {
    unsigned const requested = pending;
    uint64_t lo[N], hi[N];
#pragma unroll
    for (int i = 0; i < N; ++i)
      if (requested & (1u << i))
        combine_ld_rec(gather_record(a, a.rank, parity, t[i], record[i]), lo[i], hi[i]);
#pragma unroll
    for (int i = 0; i < N; ++i)
      if ((requested & (1u << i)) && uint32_t(hi[i] >> 32) == epoch) {
        value[i] = make_uint2(uint32_t(lo[i]), uint32_t(lo[i] >> 32));
        pending &= ~(1u << i);
      }
    if (pending && ++spins > 64)
      __nanosleep(32);
  }
}
// Rank g of a group: router job j covers expert router_job_expert(a, j) for
// the token pair 2(j % 4), 2(j % 4) + 1 of its request.
// Every routed CTA runs one router job before its own expert work.
__device__ __forceinline__ bool is_router_job(int role) { return role < kRouterJobs; }
__device__ __forceinline__ int router_job_expert(Args const &a, int job) {
  return (a.rank % GROUP_RANKS) * (E / GROUP_RANKS) + job / 4;
}
// Router jobs stage the expert's weight row and the token pair's BF16 rows at
// kernel entry with twelve bulk copies (weights, first row, second row of
// each K1536 chunk), before the CTA's startup join.
//
// DP2 entry gather, also issued here: every rank pushes its own request's
// rows to the peer rank ^ GROUP_RANKS. Router job j pushes row j / 16's
// records 96 (j % 16) .. 96 (j % 16) + 95 (producer thread i < 96 owns record
// 96 (j % 16) + i), so every (row, record) is pushed exactly once per call as
// one single-copy-atomic {four BF16, epoch} record; the peer's input pack and
// routed CTAs adopt them in place.
// Parity double buffering by the call generation needs no barrier or reset:
// the peer reaches call N+2 only after its call N+1 combine adopted this
// rank's call N+1 exit records, which this rank pushes only after its call
// N+1 adopted the peer's call N+1 gather records, i.e. after its call N (and
// all its reads of parity N&1) completed.
constexpr int kGatherPerJob = Q * kGatherRecords / kRouterJobs;
static_assert(kGatherPerJob == 96 && kGatherPerJob <= kProducers &&
              kGatherRecords % kGatherPerJob == 0);
__device__ inline void router_chains(uint8_t *smem, int tid);
__device__ inline void unpack_bf16x8(uint4 v, float (&f)[8]);
__device__ inline void routed_quant8(float const (&value)[8], uint32_t &bits, uint32_t &code);
__device__ inline void produce_router_early(uint8_t *smem, KernelArgs const &k, int job, int ptid) {
  Args const &a = k.a;
  // The request's rows depend on nothing: request them before anything else.
  int const gather_row = job / (kGatherRecords / kGatherPerJob);
  int const gather_rec = kGatherPerJob * (job % (kGatherRecords / kGatherPerJob)) + ptid;
  uint2 g = make_uint2(0u, 0u);
  if (ptid < kGatherPerJob)
    g = __ldg(reinterpret_cast<uint2 const *>(a.post_attention_norm + size_t(gather_row) * H) +
              gather_rec);
  // Routed entry gather: job j quantizes row j / 16's scale groups
  // 24 (j % 16) .. 24 (j % 16) + 23; producer thread i < 48 owns half i % 2
  // (eight values) of group 24 (j % 16) + i / 2, so the two halves of a group
  // sit in an even/odd lane pair. Threads 48..63 only complete the pair
  // shuffles of their warp.
  constexpr int kRoutedGroupsPerJob = Q * kRoutedGatherGroups / kRouterJobs;
  static_assert(kRoutedGroupsPerJob == 24 && kRoutedGatherGroups % kRoutedGroupsPerJob == 0);
  int const routed_group =
      kRoutedGroupsPerJob * (job % (kRoutedGatherGroups / kRoutedGroupsPerJob)) + ptid / 2;
  uint4 rx = make_uint4(0u, 0u, 0u, 0u);
  if (ptid < 2 * kRoutedGroupsPerJob)
    rx = __ldg(reinterpret_cast<uint4 const *>(a.post_attention_norm + size_t(gather_row) * H +
                                               16 * routed_group + 8 * (ptid & 1)));
  if (ptid == 0) {
#pragma unroll
    for (int chunk = 0; chunk < kRouterChunks; ++chunk)
      init_bar(router_chunk_bar(smem, chunk), 1);
    init_bar(smem_address(smem + kRouterRetired), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    float const *const weight = a.router_weight + size_t(router_job_expert(a, job)) * H;
    uint16_t const *const rows = a.post_attention_norm + size_t(2 * (job & 3)) * H;
#pragma unroll
    for (int chunk = 0; chunk < kRouterChunks; ++chunk) {
      uint32_t const bar = router_chunk_bar(smem, chunk);
      int const k0 = chunk * kRouterChunkK;
      expect_bytes(bar, kRouterChunkK * 4 + 2 * kRouterChunkK * 2);
      bulk_load_ef(smem + kRouterW + k0 * 4, weight + k0, kRouterChunkK * 4, bar);
      bulk_load(smem + kRouterX + k0 * 2, rows + k0, kRouterChunkK * 2, bar);
      bulk_load(smem + kRouterX + (H + k0) * 2, rows + H + k0, kRouterChunkK * 2, bar);
    }
  }
  if (ptid < 32) {
    __syncwarp();
    // Publish the initialized barriers to the consumer warps, which run
    // their chains ahead of the CTA startup join (op_router_prejoin).
    asm volatile("bar.arrive 10, 288;" ::: "memory");
  }
  // ... and to the other producer warps, which run chains too.
  producer_sync();
  uint32_t const epoch = load_relaxed_gpu(a.ready[a.rank]) + 1u, parity = epoch & 1u;
  // The routed FC1 input goes first: it heads the peer's routed FC1; the
  // BF16 rows feed only the peer's shared expert, which has slack.
  if (ptid < 64) {
    float v[8];
    unpack_bf16x8(rx, v);
    uint32_t bits, code;
    routed_quant8(v, bits, code);
    uint32_t const odd_bits = __shfl_down_sync(0xffffffffu, bits, 1);
    if (ptid < 2 * kRoutedGroupsPerJob && !(ptid & 1))
      combine_st_rec(
          routed_gather_record(a, a.rank ^ GROUP_RANKS, parity, gather_row, routed_group), bits,
          odd_bits, code, epoch);
  }
  if (ptid < kGatherPerJob)
    combine_st_rec(gather_record(a, a.rank ^ GROUP_RANKS, parity, gather_row, gather_rec), g.x, g.y,
                   epoch, epoch);
  // Producer threads compute chains 256..383 (slices 64..95), then publish
  // their partials to the reducing consumer warp without waiting for it.
  router_chains(smem, kConsumers + ptid);
  asm volatile("bar.arrive 11, 384;" ::: "memory");
}
// Router record of (token pair, expert) in the arena of `rank`.
__device__ __forceinline__ uint4 *router_record(Args const &a, int rank, uint32_t epoch, int pair,
                                                int expert) {
  return reinterpret_cast<uint4 *>(arena(a, rank) + kRouterRemote +
                                   size_t(epoch & 1u) * kRouterRemoteParityBytes) +
         size_t(pair) * E + expert;
}
// Every routed CTA selects both units' routes from the published router
// partials with the fixed split order, sigmoid and selection rule, so all
// sixteen CTAs of a token hold identical routes without a second cross-CTA
// hand-off. Each producer thread reduces one expert of both units.
__device__ inline void select_routes(Context const &c, Args const &a, int role, float bias) {
  static_assert(kProducers == E && kUnits == 2);
  int const ptid = c.producer.ptid, lane = ptid & 31;
  // Unit u's raw scores at raw_s[2Eu], its biased scores at raw_s[2Eu + E].
  float *raw_s = reinterpret_cast<float *>(c.smem + kRouteScratch);
  static_assert(kRouteScratch + kUnits * 2 * E * 4 <= kRoutedMidStage);
  {
    int const e = ptid;
    // Each thread polls its expert's two final-logit records (one per unit,
    // the record of the token's pair) with system-scope single-copy-atomic
    // loads of its own arena; only this invocation's records are adopted
    // (a record not yet visible is re-read).
    // Warp-uniform poll: the lanes of a warp own experts of different router
    // jobs; every lane reissues its pending loads until the whole warp is
    // done, keeping the warp converged.
    int const row = token_row(role);
    uint4 const *const record0 = router_record(a, a.rank, c.local_epoch, row / 2, e);
    uint4 const *const record1 = router_record(a, a.rank, c.local_epoch, Q / 2 + row / 2, e);
    bool const second = (row & 1) != 0;
    float logit0 = 0.f, logit1 = 0.f;
    bool need0 = true, need1 = true;
    do {
      uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
      if (need0)
        combine_ld_rec(record0, lo0, hi0);
      if (need1)
        combine_ld_rec(record1, lo1, hi1);
      bool const adopt0 = need0 && uint32_t(hi0 >> 32) == c.local_epoch;
      bool const adopt1 = need1 && uint32_t(hi1 >> 32) == c.local_epoch;
      logit0 = adopt0 ? __uint_as_float(second ? uint32_t(lo0 >> 32) : uint32_t(lo0)) : logit0;
      logit1 = adopt1 ? __uint_as_float(second ? uint32_t(lo1 >> 32) : uint32_t(lo1)) : logit1;
      need0 = need0 && !adopt0;
      need1 = need1 && !adopt1;
    } while (__any_sync(0xffffffffu, need0 || need1));
    float p0 = 1.f / (1.f + __expf(-logit0)), p1 = 1.f / (1.f + __expf(-logit1));
    p0 = p0 == p0 ? p0 : 0.f;
    p1 = p1 == p1 ? p1 : 0.f;
    // This thread's expert bias was requested at kernel entry, off the
    // router hand-off's critical path.
    raw_s[e] = p0;
    raw_s[E + e] = p0 + bias;
    raw_s[2 * E + e] = p1;
    raw_s[3 * E + e] = p1 + bias;
  }
  producer_sync();
  if (ptid < 32 * kUnits) {
    // Producer warp u selects unit u's routes.
    int const u = ptid / 32;
    float const *const unit_raw = raw_s + u * 2 * E, *const unit_score = unit_raw + E;
    int ids[K];
    float raw[4], score[4], weights[K];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int e = lane + i * 32;
      raw[i] = unit_raw[e];
      score[i] = unit_score[e];
    }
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
      order_candidate(key[0], candidate[0], candidate_raw[0], key[1], candidate[1],
                      candidate_raw[1]);
      order_candidate(key[2], candidate[2], candidate_raw[2], key[3], candidate[3],
                      candidate_raw[3]);
      order_candidate(key[0], candidate[0], candidate_raw[0], key[2], candidate[2],
                      candidate_raw[2]);
      order_candidate(key[1], candidate[1], candidate_raw[1], key[3], candidate[3],
                      candidate_raw[3]);
      order_candidate(key[1], candidate[1], candidate_raw[1], key[2], candidate[2],
                      candidate_raw[2]);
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
      // NaN scores: each selection step takes every lane's best by a local
      // scan, then the warp's best by key reduction, or by a shuffle tree when
      // a lane's best is NaN; this rule defines the result for every NaN case.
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
    // Lanes 0..3 each normalize one route with the same IEEE division, in
    // parallel instead of four sequential divisions on lane zero.
    if (lane < K) {
      auto ids_s = reinterpret_cast<int *>(c.smem + kRouteIds);
      auto weights_s = reinterpret_cast<float *>(c.smem + kRouteWeights);
      int id = ids[0];
      float weight = weights[0];
#pragma unroll
      for (int i = 1; i < K; ++i)
        if (lane == i) {
          id = ids[i];
          weight = weights[i];
        }
      float const w = weight / denominator;
      ids_s[u * K + lane] = id;
      weights_s[u * K + lane] = w;
    }
  }
  producer_sync();
  if (ptid < 32) {
    // FC2 pass order: the eight route units sorted by expert ID, ties by unit.
    int const *const ids_s = reinterpret_cast<int const *>(c.smem + kRouteIds);
    int const v = lane & (kUnits * K - 1), ex = ids_s[v];
    int rank = 0;
#pragma unroll
    for (int w = 0; w < kUnits * K; ++w) {
      int const ew = ids_s[w];
      rank += (ew < ex || (ew == ex && w < v)) ? 1 : 0;
    }
    if (lane < kUnits * K)
      c.smem[kFc2Order + rank] = uint8_t(v);
    // The warp barrier orders the order stores before lane zero's CTA-scope
    // release, which publishes both units' routes to every consumer warp.
    __syncwarp();
    if (!lane)
      arrive_bar(smem_address(c.smem + kRouteBar));
  }
  // Every routed CTA runs a router job: its first FC1 slots overlay the
  // entry-staged router pages.
  if (ptid == 0)
    wait_bar(smem_address(c.smem + kRouterRetired), 0);
}
// MXFP8 quantization of the shared expert input: eight consecutive values per
// lane, four lanes per 32-value group (UE8M0 scale rounded up, E4M3 satfinite).
__device__ inline void quantize_shared8(Args const &a, int t, int base, float const (&value)[8]) {
  int lane = int(threadIdx.x) & 31;
  float local_amax = fabsf(value[0]);
#pragma unroll
  for (int j = 1; j < 8; ++j)
    local_amax = fmaxf(local_amax, fabsf(value[j]));

  float shared_amax = group_max(local_amax, 4);
  uint32_t shared_code = 0;
  float shared_inv = 0.f;
  if (!(lane & 3)) {
    shared_code = m3::ue8m0_up(shared_amax * (1.f / 448.f));
    shared_inv = m3::input_inv_scale(uint8_t(shared_code));
  }
  int shared_leader = lane & ~3;
  shared_code = __shfl_sync(0xffffffffu, shared_code, shared_leader);
  shared_inv = __shfl_sync(0xffffffffu, shared_inv, shared_leader);
  uint64_t shared_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint16_t pair;
    float lo = value[2 * j] * shared_inv, hi = value[2 * j + 1] * shared_inv;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(pair) : "f"(lo), "f"(hi));
    shared_bits |= uint64_t(pair) << (16 * j);
  }
  *reinterpret_cast<uint64_t *>(a.shared_input + size_t(t) * H + base) = shared_bits;
  if (!(lane & 3))
    a.shared_input_sf[size_t(t) * (H / 32) + base / 32] = uint8_t(shared_code);
}
// NVFP4 quantization of the routed expert input: eight consecutive values per
// lane, two lanes per 16-value group (E4M3 scale amax/6 clamped to 448, RN
// E2M1 with the signed-zero rule): the lane's four code bytes and the group's
// scale code.
__device__ inline void routed_quant8(float const (&value)[8], uint32_t &bits, uint32_t &code) {
  int lane = int(threadIdx.x) & 31;
  float local_amax = fabsf(value[0]);
#pragma unroll
  for (int j = 1; j < 8; ++j)
    local_amax = fmaxf(local_amax, fabsf(value[j]));
  float routed_amax = group_max(local_amax, 2);
  uint32_t routed_code = 0;
  float routed_inv = 0.f;
  if (!(lane & 1)) {
    routed_code = m3::to_e4m3(fminf(routed_amax * (1.f / 6.f), 448.f));
    float scale = m3::e4m3(uint8_t(routed_code));
    routed_inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
    if (!(scale > 0.f))
      routed_inv = 0.f;
  }
  int routed_leader = lane & ~1;
  routed_code = __shfl_sync(0xffffffffu, routed_code, routed_leader);
  routed_inv = __shfl_sync(0xffffffffu, routed_inv, routed_leader);
  uint32_t routed_bits = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    routed_bits |= uint32_t(pack_fp4(value[2 * j] * routed_inv, value[2 * j + 1] * routed_inv))
                   << (8 * j);
  bits = routed_bits;
  code = routed_code;
}
// The four code bytes of K positions base..base+7 go to unit u's slot of the
// interleaved B operand (K32 chunk c of unit u at (2c + u) * 16), the group's
// scale byte to scales + base/16.
__device__ inline void quantize_routed8(float const (&value)[8], uint8_t *codes, uint8_t *scales,
                                        int base, int u) {
  uint32_t bits, code;
  routed_quant8(value, bits, code);
  *reinterpret_cast<uint32_t *>(codes + (2 * (base / 32) + u) * 16 + (base % 32) / 2) = bits;
  if (!(int(threadIdx.x) & 1))
    scales[base / 16] = uint8_t(code);
}
__device__ inline void unpack_bf16x8(uint4 v, float (&f)[8]) {
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    f[2 * q] = m3::from_bits((w[q] & 0xffffu) << 16);
    f[2 * q + 1] = m3::from_bits(w[q] & 0xffff0000u);
  }
}
constexpr int kInputBlocks = H / 8 / kConsumers;
struct InputLoad {
  float value[kInputBlocks][8];
};
// Load the stored BF16 boundary exactly; no RMS reduction, gamma or FP32 norm buffer.
// Shared CTA j packs call tokens j and j + kShared (the latter for j < T - kShared).
// A token of this rank's group is a caller input row, loaded here; the other
// group's rows arrive through the entry gather (op_input_pack).
__device__ inline void op_input_load(Args const &a, int t, int tid, InputLoad &r) {
  if (t / Q != group_of(a))
    return;
  uint16_t const *row = a.post_attention_norm + size_t(t % Q) * H;
#pragma unroll
  for (int b = 0; b < kInputBlocks; ++b)
    unpack_bf16x8(*reinterpret_cast<uint4 const *>(row + (tid + b * kConsumers) * 8), r.value[b]);
}
// Input pack of one call token. A token of this rank's group was loaded at
// entry (op_input_load). The other group's token is adopted straight from the
// peer's entry gather records (pushed by its router-job CTAs, see
// produce_router_early): thread i's block b covers records 2(i + 256b) and
// 2(i + 256b) + 1, all polled together, only this call's generation adopted.
__device__ inline void op_input_pack(Context const &c, Args const &a, int t, InputLoad &r) {
  if (t / Q != group_of(a)) {
    constexpr int kPolls = 2 * kInputBlocks;
    int tokens[kPolls], records[kPolls];
    uint2 w[kPolls];
#pragma unroll
    for (int i = 0; i < kPolls; ++i) {
      tokens[i] = t % Q;
      records[i] = 2 * (c.tid + (i / 2) * kConsumers) + (i & 1);
    }
    gather_adopt(a, c.local_epoch, tokens, records, w);
#pragma unroll
    for (int b = 0; b < kInputBlocks; ++b)
      unpack_bf16x8(make_uint4(w[2 * b].x, w[2 * b].y, w[2 * b + 1].x, w[2 * b + 1].y), r.value[b]);
  }
#pragma unroll
  for (int b = 0; b < kInputBlocks; ++b)
    quantize_shared8(a, t, (c.tid + b * kConsumers) * 8, r.value[b]);
  asm volatile("fence.proxy.async.global;" ::: "memory");
  publish_local(c, a, kInputReady, t);
}
// Routed FC1 inputs of a routed CTA's two units, quantized by the CTA's four
// epilogue warps straight into its shared-memory B operand (unit u's K32 code
// chunk c at kUpgateInput + (2c + u) * 16, its scales at kUpgateInputScale +
// u * H / 16): no input-pack publication, flag poll or bulk copy on the FC1
// path. This rank's group's row is the caller input; the other group's row is
// adopted already quantized from the peer's routed entry gather records. Both
// use the routed NVFP4 rule (routed_quant8) on the same exact BF16 values.
__device__ inline void quantize_upgate_input(Context const &c, Args const &a, int role) {
  constexpr int kBlocks = H / 8 / 128;
  static_assert(H % (8 * 128) == 0 && kBlocks == 6);
  int const row = token_row(role), tid = c.tid, own = group_of(a), other = 1 - own;
  uint8_t *const codes = c.smem + kUpgateInput;
  {
    // This rank's group's row: the caller input, quantized here.
    uint16_t const *const src = a.post_attention_norm + size_t(row) * H;
    uint4 w[kBlocks];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b)
      w[b] = __ldg(reinterpret_cast<uint4 const *>(src + (tid + b * 128) * 8));
    uint8_t *const scales = c.smem + kUpgateInputScale + own * (H / 16);
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      float v[8];
      unpack_bf16x8(w[b], v);
      quantize_routed8(v, codes, scales, (tid + b * 128) * 8, own);
    }
  }
  {
    // The other group's row: its owners' NVFP4 codes and scale codes, adopted
    // from the routed gather records (scale groups tid, tid + 128, tid + 256),
    // only this call's generation adopted.
    constexpr int kPolls = kRoutedGatherGroups / 128;
    static_assert(kPolls == 3);
    uint32_t const parity = c.local_epoch & 1u;
    uint8_t *const scales = c.smem + kUpgateInputScale + other * (H / 16);
    uint64_t lo[kPolls], hi[kPolls];
    unsigned pending = (1u << kPolls) - 1u;
    int spins = 0;
    while (pending) {
      unsigned const requested = pending;
      uint64_t l[kPolls], h[kPolls];
#pragma unroll
      for (int i = 0; i < kPolls; ++i)
        if (requested & (1u << i))
          combine_ld_rec(routed_gather_record(a, a.rank, parity, row, tid + 128 * i), l[i], h[i]);
#pragma unroll
      for (int i = 0; i < kPolls; ++i)
        if ((requested & (1u << i)) && uint32_t(h[i] >> 32) == c.local_epoch) {
          lo[i] = l[i];
          hi[i] = h[i];
          pending &= ~(1u << i);
        }
      if (pending && ++spins > 64)
        __nanosleep(32);
    }
#pragma unroll
    for (int i = 0; i < kPolls; ++i) {
      int const group = tid + 128 * i;
      *reinterpret_cast<uint2 *>(codes + (2 * (group / 2) + other) * 16 + (group % 2) * 8) =
          make_uint2(uint32_t(lo[i]), uint32_t(lo[i] >> 32));
      scales[group] = uint8_t(hi[i]);
    }
  }
  // Pad the B operand past the last K32 chunk pair for the shifted N columns.
  if (tid < 32)
    reinterpret_cast<uint32_t *>(codes + kUnits * (H / 2))[tid] = 0;
  // The MMA reads the codes through the async proxy; the join publishes
  // every warp's codes and scales to the scale stores and the issuer.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync 3,128;" ::: "memory");
}
} // namespace mega_moe_b2::kernels
