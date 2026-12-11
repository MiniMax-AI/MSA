#pragma once
#include "include/sm100/common/tma.cuh"

namespace moe_b1::kernels {
constexpr int kRouterK = 256;
// Router partials travel as single-copy-atomic 64-bit records {FP32 bits,
// epoch}; the epoch tag is the readiness proof, so jobs publish without a
// release fence. Only the owner group routes: owner rank g = rank % GROUP_RANKS
// computes experts [32g, 32g + 32) for all eight tokens as 96 jobs of four
// experts x K512 and pushes every record into the arena of all eight ranks
// (itself included), laid out [parity][split][token][expert]. Each expert's
// FP32 chain is computed by exactly one rank in the fixed order, so every rank
// selects identical routes from its own copy. Each receiver slot has one
// writer per call; parity double buffering by the call generation, as for the
// entry gather records.
constexpr size_t kRouterRemote = size_t(9) << 20;
constexpr size_t kRouterRemoteParityBytes = size_t(kRouterSplits) * T * E * 8;
static_assert(kRouterRemote + 2 * kRouterRemoteParityBytes <= (size_t(10) << 20));
// One-shot CTA barrier: this CTA's router job has finished reading its
// entry-staged pages.
constexpr int kRouterRetired = 800;
static_assert(kRouterBar + 2 * 8 <= kRouterRetired && kRouterRetired + 8 <= 832);
constexpr int kRouterPages = (H / kRouterSplits) / kRouterK;
// Fused router page: the job's four FP32 weight rows of one K256 page, row e
// at e * kFusedRouterStride floats (one bulk copy per row), then the token
// vectors as exact FP32 values split into a low (tokens 0..3) and a high
// (tokens 4..7) 16-byte vector per K position. The token vectors are
// broadcasts to the lanes of a K position.
constexpr int kFusedRouterStride = 260;
constexpr int kFusedRouterXLo = 16 * kFusedRouterStride * 4;
constexpr int kFusedRouterXHi = kFusedRouterXLo + kRouterK * 16;
constexpr int kFusedRouterPartials = 2 * kSlotBytes;
static_assert(kFusedRouterStride % 32 == 4 && (kFusedRouterStride * 4) % 16 == 0 &&
              kFusedRouterStride >= kRouterK);
static_assert(kFusedRouterXHi + kRouterK * 16 <= kSlotBytes && kFusedRouterXLo % 16 == 0);
static_assert(kRouterPages <= kSlots);
static_assert((H / kRouterSplits) % kRouterK == 0 && kRouterK % 64 == 0);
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
// of token t.
__device__ __forceinline__ void *gather_record(Args const &a, int receiver, uint32_t parity, int t,
                                               int record) {
  return arena(a, receiver) + kGatherRecv + size_t(parity) * kGatherParityBytes +
         (size_t(t) * kGatherRecords + size_t(record)) * kGatherRecBytes;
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
// Owner g's router job (tile, split) covers experts router_job_expert + 0..3.
constexpr int kRouterJobExperts = 4;
static_assert(GROUP_RANKS * T * kRouterJobExperts == E);
__device__ __forceinline__ int router_job_expert(Args const &a, int tile) {
  return (a.rank % GROUP_RANKS) * (E / GROUP_RANKS) + tile * kRouterJobExperts;
}
// BF16 column q (0..3) of a four-column gather payload as its exact FP32 bits.
__device__ __forceinline__ uint32_t gather_fp32(uint32_t w0, uint32_t w1, int q) {
  uint32_t const w = q < 2 ? w0 : w1;
  return (q & 1) ? (w & 0xffff0000u) : (w << 16);
}
// Fused router jobs stage both weight pages and their BF16 token vectors at
// kernel entry. Two dedicated one-shot barriers join the packing warps with
// the weight transfer.
//
// DP2 entry gather, fused here: only the owner group runs router jobs.
// Producer thread i owns K positions 4i..4i+3 of the job's split (gather
// record c) for all eight tokens. The rows are caller inputs, read at entry,
// and every (token, record) is pushed to rank ^ GROUP_RANKS exactly once per
// call (by the job of tile t of its split) as one single-copy-atomic {four
// BF16, epoch} record; the other group's input pack (select kernel) adopts
// them in place. The other group does not route (see kRouterRemote).
// Parity double buffering by the call generation needs no barrier or reset:
// the owner peer reaches call N+2 only after its call N+1 combine adopted
// this rank's call N+1 FC2 partials, which this rank pushes only after its
// call N+1 adopted the call N+1 gather records, i.e. after its call N (and
// all its reads of parity N&1) completed.
__device__ inline void produce_router_early(uint8_t *smem, KernelArgs const &k, int job, int ptid) {
  static_assert(kRouterPages == 2 && kRouterPages <= kSlots && kRouterK == 2 * kProducers);
  static_assert(H / kRouterSplits == 4 * kProducers && kRouterK == 4 * 64);
  static_assert(GROUP_RANKS == 4 && kRouterJobs / kRouterSplits == T);
  Args const &a = k.a;
  uint32_t const bars = smem_address(smem + kRouterBar);
  int const tile = job / kRouterSplits, split = job % kRouterSplits;
  int const record = split * (H / kRouterSplits / 4) + ptid;
  // The owner's rows depend on nothing: request them before anything else.
  uint2 x[T];
#pragma unroll
  for (int t = 0; t < T; ++t)
    x[t] = __ldg(reinterpret_cast<uint2 const *>(a.post_attention_norm + size_t(t) * H) + record);
  uint32_t const epoch = load_relaxed_gpu(a.ready[a.rank]) + 1u, parity = epoch & 1u;
  if (ptid < 32) {
    // Warp 0 initializes both one-shot barriers and requests both weight
    // pages without waiting for the other producer warps; their arrivals
    // follow the producer join below. Each page's token vectors are written
    // by the two producer warps owning its K256.
    if (ptid == 0) {
      init_bar(bars, 2);
      init_bar(bars + 8, 2);
      init_bar(smem_address(smem + kRouterRetired), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
      for (int stage = 0; stage < kRouterPages; ++stage)
        expect_page(bars + stage * 8, kRouterJobExperts * kRouterK * 4);
    }
    __syncwarp();
    if (ptid < kRouterPages * kRouterJobExperts) {
      // Each of eight lanes copies one expert row (K256 of FP32, 1 KiB) of
      // one page into its padded row 0..3; no tensor-map descriptor is needed.
      int const stage = ptid / kRouterJobExperts, row = ptid % kRouterJobExperts;
      float const *const src = a.router_weight + size_t(router_job_expert(a, tile) + row) * H +
                               split * (H / kRouterSplits) + stage * kRouterK;
      bulk_load_ef(smem + kRingOffset + stage * kSlotBytes + row * (kFusedRouterStride * 4), src,
                   kRouterK * 4, bars + stage * 8);
    }
    __syncwarp();
    // Publish the initialized page barriers to the consumer warps
    // (op_router_prejoin).
    asm volatile("bar.arrive 10, 288;" ::: "memory");
  }
  // Warp 0's barrier initialization precedes every arrival.
  producer_sync();
  // Each BF16 code becomes its exact FP32 value (the code in the upper
  // half), stored as the FFMA2 operand pairs (t0,t1),(t2,t3) | (t4,t5),(t6,t7).
  int const stage = ptid / 64, kk0 = (ptid % 64) * 4;
  uint8_t *const page = smem + kRingOffset + stage * kSlotBytes;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    *reinterpret_cast<uint4 *>(page + kFusedRouterXLo + (kk0 + q) * 16) =
        make_uint4(gather_fp32(x[0].x, x[0].y, q), gather_fp32(x[1].x, x[1].y, q),
                   gather_fp32(x[2].x, x[2].y, q), gather_fp32(x[3].x, x[3].y, q));
    *reinterpret_cast<uint4 *>(page + kFusedRouterXHi + (kk0 + q) * 16) =
        make_uint4(gather_fp32(x[4].x, x[4].y, q), gather_fp32(x[5].x, x[5].y, q),
                   gather_fp32(x[6].x, x[6].y, q), gather_fp32(x[7].x, x[7].y, q));
  }
  // The proxy fence waits for every global store still in flight, so it runs
  // before the NVLink gather push below: the router job's page arrivals do
  // not wait for a remote store's acknowledgement.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if ((ptid & 31) == 0)
    arrive_bar(bars + stage * 8);
  // Every producer warp has fenced before any of them pushes.
  producer_sync();
  {
    // Push token `tile`'s record of this thread's K positions to the peer.
    uint2 v = x[0];
#pragma unroll
    for (int t = 1; t < T; ++t)
      if (tile == t)
        v = x[t];
    combine_st_rec(gather_record(a, a.rank ^ GROUP_RANKS, parity, tile, record), v.x, v.y, epoch,
                   epoch);
  }
}
// The parity slab of the remote router records in the arena of `rank`.
__device__ __forceinline__ uint64_t *router_remote(Args const &a, int rank, uint32_t epoch) {
  return reinterpret_cast<uint64_t *>(arena(a, rank) + kRouterRemote +
                                      size_t(epoch & 1u) * kRouterRemoteParityBytes);
}
__device__ __forceinline__ void router_remote_store(uint64_t *p, uint32_t bits, uint32_t epoch) {
  uint64_t const record = uint64_t(bits) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.sys.global.b64 [%0],%1;" ::"l"(p), "l"(record) : "memory");
}
__device__ __forceinline__ uint64_t router_remote_load(uint64_t const *p) {
  uint64_t record;
  asm volatile("ld.relaxed.sys.global.b64 %0,[%1];" : "=l"(record) : "l"(p) : "memory");
  return record;
}
// Token t's FP32 router logit of expert e from the published router
// partials (any CTA of a route-stage kernel; every rank holds the same records).
__device__ inline float router_logit(Args const &a, int t, int e, uint32_t epoch) {
  // Each thread polls its expert's twelve epoch-tagged split records
  // directly. All pending loads issue before any tag is inspected, and only
  // this invocation's records are adopted (any record not yet visible is
  // re-read). The FP32 sum keeps the split order.
  // Every rank polls its own copy of the four owners' pushed records with
  // system-scope loads.
  uint64_t const *const records = router_remote(a, a.rank, epoch) + size_t(t) * E + e;
  float part[kRouterSplits];
  uint32_t pending = (1u << kRouterSplits) - 1u;
#pragma unroll
  for (int split = 0; split < kRouterSplits; ++split)
    part[split] = 0.f;
  // Warp-uniform poll: the lanes of a warp own experts of eight different
  // router jobs, so their pending masks differ; every lane therefore
  // reissues all twelve loads and adopts branch-free until the whole warp
  // is done, keeping the warp converged instead of splitting it into lane
  // groups that poll in turn.
  // Two interleaved passes, offset by about half a round trip, halve the
  // delay between the last record landing and its detection.
  uint64_t value_a[kRouterSplits], value_b[kRouterSplits];
  auto issue = [&](uint64_t(&value)[kRouterSplits]) {
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split)
      value[split] = router_remote_load(records + size_t(split) * T * E);
  };
  auto adopt_all = [&](uint64_t const(&value)[kRouterSplits]) {
#pragma unroll
    for (int split = 0; split < kRouterSplits; ++split) {
      bool const adopt = ((pending >> split) & 1u) && uint32_t(value[split] >> 32) == epoch;
      part[split] = adopt ? __uint_as_float(uint32_t(value[split])) : part[split];
      pending = adopt ? pending & ~(1u << split) : pending;
    }
  };
  issue(value_a);
  __nanosleep(128);
  issue(value_b);
  adopt_all(value_a);
  while (__any_sync(0xffffffffu, pending != 0u)) {
    issue(value_a);
    adopt_all(value_b);
    if (!__any_sync(0xffffffffu, pending != 0u))
      break;
    issue(value_b);
    adopt_all(value_a);
  }
  float logit = 0.f;
#pragma unroll
  for (int split = 0; split < kRouterSplits; ++split)
    logit += part[split];
  return logit;
}
// Top-4 selection of one token from its 128 sigmoid scores (raw) and biased
// scores (score), executed by one full warp: every lane returns the same
// four expert IDs, their raw sigmoid weights and the denominator.
__device__ inline void select_top4(float const *raw_s, float const *score_s, int lane,
                                   int (&ids)[K], float (&weights)[K], float &denominator) {
  {
    float raw[4], score[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int e = lane + i * 32;
      raw[i] = raw_s[e];
      score[i] = score_s[e];
    }
    denominator = 0.f;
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
  }
}
// Lanes 0..3 each normalize one route with the same IEEE division, in
// parallel instead of four sequential divisions on lane zero.
__device__ inline void write_route_table(Args const &a, int t, int lane, int const (&ids)[K],
                                         float const (&weights)[K], float denominator) {
  if (lane < K) {
    int id = ids[0];
    float weight = weights[0];
#pragma unroll
    for (int i = 1; i < K; ++i)
      if (lane == i) {
        id = ids[i];
        weight = weights[i];
      }
    float const w = weight / denominator;
    route_table_ids(a)[t * K + lane] = id;
    route_table_weights(a)[t * K + lane] = w;
  }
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
// NVFP4 quantization of token t's routed expert input into the FC1 B operand
// layout of the arena (routed_input): K32 block j of token t at j * 128 +
// 16t (eight tokens x 16 bytes per K32 block, the expert-grouped FC1 MMA's
// K-major core matrices); the token's scale row at routed_input_sf + t * H/16.
// E4M3 scale of amax / 6 per 16 values (two lanes per group).
__device__ inline void quantize_routed_b8(Args const &a, int t, int base, float const (&value)[8]) {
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
  *reinterpret_cast<uint32_t *>(a.routed_input + (base / 32) * 128 + t * 16 + (base % 32) / 2) =
      routed_bits;
  if (!(lane & 1))
    a.routed_input_sf[size_t(t) * (H / 16) + base / 16] = uint8_t(routed_code);
}
__device__ inline void unpack_bf16x8(uint4 v, float (&f)[8]) {
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    f[2 * q] = m3::from_bits((w[q] & 0xffffu) << 16);
    f[2 * q + 1] = m3::from_bits(w[q] & 0xffff0000u);
  }
}
// Route stage, second kernel (select_kernel, launched programmatically after
// the route kernel): CTA (token t, slice j) of kSelectSlices per token,
// small enough to stay co-resident with an FC1 CTA.
// - Input pack of columns [512j, 512j + 512) of token t by threads 0..63
//   (eight values each, the input pack's MXFP8 and NVFP4 rules): on the
//   owner group from the caller row (before the wait), on the other group
//   from the owner peer's entry gather records.
// - Slice 0 of token t selects the token's routes from the published router
//   partials and stores them in the route table.
// Everything written by an earlier kernel of this call (this rank's router
// records) and every cross-rank record is read after griddepcontrol.wait.
constexpr int kSelectSlices = H / 512, kSelectThreads = E, kSelectGrid = T * kSelectSlices;
static_assert(kSelectThreads == 128 && 512 == 64 * 8);
__device__ inline void op_select_slice(KernelArgs const &k, int t, int slice, float bias,
                                       float *raw_s, float *score_s) {
  Args const &a = k.a;
  int const tid = int(threadIdx.x), lane = tid & 31;
  uint32_t const epoch = load_relaxed_gpu(a.ready[a.rank]) + 1u;
  int const base = slice * 512 + tid * 8;
  bool const owner = is_owner(a);
  // The owner's row is a caller input: pack it before the wait.
  if (owner && tid < 64) {
    float v[8];
    unpack_bf16x8(*reinterpret_cast<uint4 const *>(a.post_attention_norm + size_t(t) * H + base),
                  v);
    quantize_shared8(a, t, base, v);
    quantize_routed_b8(a, t, base, v);
  }
  pdl_wait();
  if (!owner && tid < 64) {
    int const tokens[2] = {t, t}, records[2] = {base / 4, base / 4 + 1};
    uint2 w[2];
    gather_adopt(a, epoch, tokens, records, w);
    float v[8];
    unpack_bf16x8(make_uint4(w[0].x, w[0].y, w[1].x, w[1].y), v);
    quantize_shared8(a, t, base, v);
    quantize_routed_b8(a, t, base, v);
  }
  // The FC1 kernel reads both packs through TMA.
  if (tid < 64)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  // Only slice 0 stores the token's routes: the other slices of the token
  // neither poll the router records nor select, which keeps their polling
  // traffic off L2 while slice 0 waits for the last remote record.
  if (slice != 0)
    return;
  {
    int const e = tid;
    float const logit = router_logit(a, t, e, epoch);
    float p = 1.f / (1.f + __expf(-logit));
    p = p == p ? p : 0.f;
    raw_s[e] = p;
    // This thread's expert bias was requested at kernel entry.
    score_s[e] = p + bias;
  }
  __syncthreads();
  if (tid < 32) {
    int ids[K];
    float weights[K], denominator;
    select_top4(raw_s, score_s, lane, ids, weights, denominator);
    write_route_table(a, t, lane, ids, weights, denominator);
  }
}
} // namespace moe_b1::kernels
