#pragma once
#include "include/sm100/common/schedule.cuh"
#include "include/sm100/common/tma.cuh"
namespace mega_moe_b1::kernels {
// One completion-arrival counter line in the once-initialized private arena.
constexpr size_t kCombineArrive = 2 * 1024 * 1024;
static_assert(kCombineArrive >= (size_t(1) << 20));
// Sender-pushed single-copy-atomic 16B records in the receiver's arena:
// [parity][role][sender][record] = {bf16 x6, epoch}. Every routed CTA owns
// one 384-row output chunk of its token, carried by 64 records per sender.
// Parity double buffering (comm_epoch&1) makes call N+1's writes land in the
// slab last read at call N-1, never the one read at call N.
constexpr int kFusedRecords = kChunkRows / 6;
constexpr size_t kCombinePayload = 4 * 1024 * 1024;
constexpr size_t kCombineRecBytes = 16;
constexpr size_t kCombineParityBytes = size_t(kRouted) * WORLD * kFusedRecords * kCombineRecBytes;
static_assert(kFusedRecords == 64 && kChunkRows == 6 * kFusedRecords);
static_assert(kCombinePayload + 2 * kCombineParityBytes <= kRoutedRecords);
__device__ inline void *combine_record(Args const &a, int receiver, uint32_t parity, int role,
                                       int sender, int record) {
  return arena(a, receiver) + kCombinePayload + size_t(parity) * kCombineParityBytes +
         ((size_t(role) * WORLD + sender) * size_t(kFusedRecords) + size_t(record)) *
             kCombineRecBytes;
}
// Round-to-nearest-even FP32 -> BF16 in one hardware conversion. For every
// non-NaN input (subnormals and overflow to infinity included) this is
// bit-identical to m3::to_bf16; a NaN stays a NaN.
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float bf16_round_rn(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(r) : "f"(x));
  return __uint_as_float(uint32_t(r) << 16);
}
__device__ __forceinline__ uint64_t combine_pair(float lo, float hi) {
  return uint64_t(__float_as_uint(lo)) | (uint64_t(__float_as_uint(hi)) << 32);
}
__device__ __forceinline__ uint64_t combine_expand_pair(uint32_t bits) {
  // The wire codes are already rounded BF16 values. Expand their bits into
  // two full FP32 operands without another conversion or rounding boundary.
  return uint64_t(bits << 16) | (uint64_t(bits & 0xffff0000u) << 32);
}
// Rank-ordered reduction of one packed BF16 pair, then the residual add.
__device__ __forceinline__ uint32_t combine_reduce_pair(uint32_t const (&bits)[WORLD],
                                                        float residual_lo, float residual_hi) {
  uint64_t total = 0;
  // Each packed lane retains the rank 0..7 FP32 addition sequence.
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    uint64_t const r = combine_expand_pair(bits[q]);
    asm("add.rn.f32x2 %0,%0,%1;" : "+l"(total) : "l"(r));
  }
  uint32_t const reduced =
      bf16x2_rn(__uint_as_float(uint32_t(total >> 32)), __uint_as_float(uint32_t(total)));
  uint64_t output = combine_expand_pair(reduced);
  uint64_t const residual = combine_pair(residual_lo, residual_hi);
  asm("add.rn.f32x2 %0,%0,%1;" : "+l"(output) : "l"(residual));
  return bf16x2_rn(__uint_as_float(uint32_t(output >> 32)), __uint_as_float(uint32_t(output)));
}

// Combine staging written by two idle consumer warps during routed FC2: the
// FP32 shared down rows of this CTA's chunk, then its BF16 residual rows.
constexpr int kCombineShared = kRoutedMidStage + 256;
constexpr int kCombineResidual = kCombineShared + kChunkRows * 4;
static_assert(kCombineShared >= kRoutedMidStage + 128 + K * 4 * kMidScaleBytes);
static_assert(kCombineResidual + kChunkRows * 2 <= kSmemBytes && kCombineShared % 16 == 0);

// Warps 2-3 acquire the shared down publications covering this CTA's chunk
// while routed FC2 runs, and stage its FP32 rows and the residual rows on chip.
// A 384-row chunk spans at most two 512-row shared down publications: its
// first and its last row's.
static_assert(kChunkRows <= kSharedRows);
__device__ inline void stage_combine_inputs(Context const &c, Args const &a, int role, int i) {
  int const t = token(role), row0 = chunk(role) * kChunkRows;
  // The residual is an input independent of every stage of this call.
  // Only the owner group's ranks hold the residual and output rows.
  if (i < kChunkRows * 2 / 16 && is_owner(a))
    *reinterpret_cast<uint4 *>(c.smem + kCombineResidual + i * 16) =
        *reinterpret_cast<uint4 const *>(a.attention_residual + size_t(t) * H + row0 + i * 8);
  if (i < 2)
    wait_local(a, kDownReady, kRouted + (row0 + i * (kChunkRows - 1)) / kSharedRows, c.local_epoch);
  // The barrier extends the poller's gpu-scope acquire to both warps.
  asm volatile("bar.sync 8, 64;" ::: "memory");
  float const *src = c.shared_down + size_t(t) * H + row0;
  for (int v = i; v < kChunkRows / 4; v += 64)
    *reinterpret_cast<float4 *>(c.smem + kCombineShared + v * 16) =
        __ldcg(reinterpret_cast<float4 const *>(src) + v);
  asm volatile("bar.sync 8, 64;" ::: "memory");
  if (i == 0)
    arrive_bar(smem_address(c.smem + kSharedSeenBar));
}

// Fused combine and push all-reduce of one 384-row chunk. Epilogue thread
// j<128 holds the FP32 FC2 rows j+128m (m=0..2) of all four routes. It forms
// its three BF16 partials in the fixed arithmetic order (BF16 alpha-scaled
// route outputs, BF16 route weights, route-order FP32 sum, BF16(BF16(shared)
// + routed)); lanes l and l^16 then share one 16B record {six BF16, epoch},
// pushed into the arena of every owner-group rank. Owner ranks poll their
// seven remote records for generation equality and reduce all eight rank
// payloads in rank order; the other group only sends.
//
// Why the generation-equality poll always terminates and reads call-N data:
// sender r writes records for call N with parity N&1 and generation N into
// owner q. The only other writes that ever land in that slab are r's calls
// N-2/N+2. If r is an owner, r enters call N+2 only after its call N+1 poll
// observed q's call-N+1 records, which q wrote after its call-N kernel fully
// exited. If r is not an owner, r enters call N+2 only after adopting the
// call-N+2 gather records of its owner peer o = r ^ GROUP_RANKS, which o
// pushes at the start of its call N+2, after its call N+1 poll observed q's
// call-N+1 records - again written after q's call N exited. Either way q's
// call-N reads of parity N&1 have finished. Kernel boundaries on every rank
// are full fences, and the b128 record accesses are morally-strong relaxed
// atomics on the same location, so a call-N reader can only ever observe
// generation N-2 (stale, keeps polling) or N (correct) in its slab.
//
// Completion: thread 0 of every routed CTA adds one to a monotonic arena
// counter; the final arrival (previous == comm_epoch*kRouted-1) publishes the
// ready epoch. The counter is never reset, so repeated calls and graph
// replays stay valid.
__device__ inline void fused_combine_allreduce(Context const &c, Args const &a, int role,
                                               float const (&value)[12], float const (&alpha)[K],
                                               float const (&weight)[K]) {
  static_assert(WORLD == 8 && kChunkTiles == 3);
  int const tid = c.tid, lane = tid & 31, warp = tid >> 5;
  int const t = token(role), row0 = chunk(role) * kChunkRows;
  uint32_t const epoch = c.comm_epoch, parity = epoch & 1u;
  // The staged shared rows and residual rows of this chunk.
  wait_bar(smem_address(c.smem + kSharedSeenBar), 0);
  float const *const shared_s = reinterpret_cast<float const *>(c.smem + kCombineShared);
  uint16_t const *const residual_s = reinterpret_cast<uint16_t const *>(c.smem + kCombineResidual);
  float sum[kChunkTiles];
#pragma unroll
  for (int m = 0; m < kChunkTiles; ++m) {
    float const shared = bf16_round_rn(shared_s[m * 128 + tid]);
    float routed = 0.f;
#pragma unroll
    for (int s = 0; s < K; ++s)
      routed = fmaf(bf16_round_rn(value[s * kChunkTiles + m] * alpha[s]), weight[s], routed);
    sum[m] = shared + routed;
  }
  // own01 = {row tid, row tid+128}, own2 = {row tid+256} in its low half.
  uint32_t const own01 = bf16x2_rn(sum[1], sum[0]), own2 = bf16x2_rn(sum[2], sum[2]);
  uint32_t const other01 = __shfl_xor_sync(0xffffffffu, own01, 16);
  uint32_t const other2 = __shfl_xor_sync(0xffffffffu, own2, 16);
  bool const low = lane < 16;
  // Record {lo-lane rows +0,+128,+256, hi-lane rows +0,+128,+256}.
  uint32_t const lo01 = low ? own01 : other01, lo2 = low ? own2 : other2;
  uint32_t const hi01 = low ? other01 : own01, hi2 = low ? other2 : own2;
  uint32_t const w0 = lo01, w1 = (lo2 & 0xffffu) | (hi01 << 16), w2 = (hi01 >> 16) | (hi2 << 16);
  int const record = warp * 16 + (lane & 15);
  // Reduce to the owner group: the chunk's partial goes only to the four ranks
  // of the data-parallel group holding the tokens (excluding this rank).
  // Lanes l<16 push to the group's first two ranks, lanes l>=16 to its last two.
  int const group_base = a.owner_group * GROUP_RANKS;
  bool const owner = is_owner(a);
#pragma unroll
  for (int g = 0; g < GROUP_RANKS; ++g) {
    int const q = group_base + g;
    if ((g < GROUP_RANKS / 2) == low && q != a.rank)
      combine_st_rec(combine_record(a, q, parity, role, a.rank, record), w0, w1, w2, epoch);
  }
  // The completion counter only elects which CTA publishes the completion
  // epoch, whose sole reader is this rank's next invocation, ordered after
  // this kernel by the stream, so its relaxed arrival issues here, before the
  // records are polled.
  uint32_t arrival = 0u;
  if (tid == 0)
    asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],%2;"
                 : "=r"(arrival)
                 : "l"(arena(a, a.rank) + kCombineArrive), "r"(1u)
                 : "memory");
  // A rank outside the owner group only contributes its partial.
  if (!owner) {
    if (tid == 0 && arrival + 1u == epoch * uint32_t(kRouted))
      asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(epoch)
                   : "memory");
    return;
  }
  // Residual rows of this lane: tid, tid+128, tid+256 of the chunk.
  float residual[kChunkTiles];
#pragma unroll
  for (int m = 0; m < kChunkTiles; ++m)
    residual[m] = m3::bf16(residual_s[m * 128 + tid]);
  // Both lanes of a pair poll the same records; each keeps its own half.
  // Every remote entry is overwritten by its current generation before
  // pending becomes zero; only this rank retains the local initialization.
  uint32_t bits0[WORLD], bits1[WORLD], bits2[WORLD];
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    bits0[q] = w0;
    bits1[q] = w1;
    bits2[q] = w2;
  }
  {
    unsigned pending = 0xffu & ~(1u << a.rank);
    int spins = 0;
    while (pending) {
      // All independent record loads issue before any returned epoch is
      // inspected. Only current-generation words are adopted.
      // Every remote record is reloaded on every pass (warp-uniform: the
      // rank is uniform), not only the still-pending ones.
      unsigned const requested = pending;
      uint64_t lo[WORLD], hi[WORLD];
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if (q != a.rank)
          combine_ld_rec(combine_record(a, a.rank, parity, role, q, record), lo[q], hi[q]);
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        if ((requested & (1u << q)) && uint32_t(hi[q] >> 32) == epoch) {
          bits0[q] = uint32_t(lo[q]);
          bits1[q] = uint32_t(lo[q] >> 32);
          bits2[q] = uint32_t(hi[q]);
          pending &= ~(1u << q);
        }
      if (pending && ++spins > 256)
        __nanosleep(32);
    }
  }
  // Unpack this lane's three rows from each rank payload: lo-lane rows are
  // {w0.lo, w0.hi, w1.lo}, hi-lane rows are {w1.hi, w2.lo, w2.hi}.
  uint32_t first[WORLD], second[WORLD];
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    first[q] = low ? bits0[q] : __byte_perm(bits1[q], bits2[q], 0x5432);
    second[q] = low ? (bits1[q] & 0xffffu) : (bits2[q] >> 16);
  }
  uint32_t const r01 = combine_reduce_pair(first, residual[0], residual[1]);
  uint32_t const r2 = combine_reduce_pair(second, residual[2], residual[2]);
  uint16_t *const out = a.out + size_t(t) * H + row0 + tid;
  out[0] = uint16_t(r01);
  out[128] = uint16_t(r01 >> 16);
  out[256] = uint16_t(r2);
  // The final arrival publishes the epoch after its own chunk's stores.
  // Kernel completion orders every chunk's stores before the next
  // invocation, the epoch's only reader.
  if (tid == 0 && arrival + 1u == epoch * uint32_t(kRouted))
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(epoch)
                 : "memory");
}
} // namespace mega_moe_b1::kernels
