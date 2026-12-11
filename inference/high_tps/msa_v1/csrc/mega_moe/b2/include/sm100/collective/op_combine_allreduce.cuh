#pragma once
#include "include/sm100/common/schedule.cuh"
#include "include/sm100/common/tma.cuh"
namespace mega_moe_b2::kernels {
// One completion-arrival counter line in the once-initialized private arena.
constexpr size_t kCombineArrive = 2 * 1024 * 1024;
static_assert(kCombineArrive >= kSharedPartials + size_t(T) * H * sizeof(float));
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
// FP32 shared down rows of this CTA's chunk for both units, then the BF16
// residual rows of this rank's group's unit. It overlays the FC1 bridge and
// the route scratch, both retired before FC2 begins.
constexpr int kCombineShared = kBridgeOffset;
constexpr int kCombineResidual = kCombineShared + kUnits * kChunkRows * 4;
static_assert(kCombineResidual + kChunkRows * 2 <= kRoutedMidStage && kCombineShared % 16 == 0);

// Warps 2-3 (thread i = 0..63) acquire the shared down publications covering
// this CTA's chunk while routed FC2 runs, and stage its FP32 rows of both
// units and the residual rows on chip. A 384-row chunk spans at most two
// 512-row shared down publications: its first and its last row's.
static_assert(kChunkRows <= kSharedRows);
__device__ inline void stage_combine_inputs(Context const &c, Args const &a, int role, int i) {
  int const row0 = chunk(role) * kChunkRows;
  // The residual is an input independent of every stage of this call.
  if (i < kChunkRows * 2 / 16)
    *reinterpret_cast<uint4 *>(c.smem + kCombineResidual + i * 16) =
        *reinterpret_cast<uint4 const *>(a.attention_residual + size_t(token_row(role)) * H + row0 +
                                         i * 8);
  if (i < 2)
    wait_local(a, kDownReady, kRouted + (row0 + i * (kChunkRows - 1)) / kSharedRows, c.local_epoch);
  // The barrier extends the poller's gpu-scope acquire to both warps.
  asm volatile("bar.sync 8, 64;" ::: "memory");
#pragma unroll
  for (int u = 0; u < kUnits; ++u) {
    float const *src = c.shared_down + size_t(unit_token(role, u)) * H + row0;
    for (int v = i; v < kChunkRows / 4; v += 64)
      *reinterpret_cast<float4 *>(c.smem + kCombineShared + u * kChunkRows * 4 + v * 16) =
          __ldcg(reinterpret_cast<float4 const *>(src) + v);
  }
  asm volatile("bar.sync 8, 64;" ::: "memory");
  if (i == 0)
    arrive_bar(smem_address(c.smem + kSharedSeenBar));
}

// Two-phase exit push. The chunk's rows 0..191 (row tile 0 and the first half
// of row tile 1) are combined and pushed as soon as row tiles 0 and 1 of all
// eight route units have retired (stream positions 0..15, kRowsAB), while the
// last eight FC2 tiles (row tile 2) still stream; rows 192..383 follow after
// the final tiles. Each unit's BF16 partial rows are staged at kExitStage;
// record k (0..63) of a unit carries rows 6k..6k+5 (rows 6k+2i, 6k+2i+1 in
// word i, the lower row in the low half), so phase p owns records
// 32p..32p+31. The arithmetic of every row is independent of the phases:
// BF16 alpha-scaled route outputs, BF16 route weights, route-order FP32 sum,
// BF16(BF16(shared) + routed), then the receiving rank's rank-ordered FP32
// sum and residual.
constexpr int kExitStage = 229376;
constexpr int kExitSplitRows = kChunkRows / 2, kExitSplitTiles = 16;
constexpr int kRowsAB = 232192;
static_assert(kExitSplitRows % 6 == 0 && kExitSplitRows == 192 && kExitSplitTiles == 2 * 8);
static_assert(kExitStage + kUnits * kChunkRows * 2 <= 231936 && kRowsAB + 8 <= 232448);
__device__ __forceinline__ uint32_t bf16_bits_rn(float x) { return bf16x2_rn(x, x) & 0xffffu; }
// Stage row tile m's partial of unit u for this thread's row (tid + 128 m).
// vals[s] holds route unit u * K + s's FC2 accumulator for that row.
__device__ __forceinline__ void combine_stage_row(Context const &c, int u, int m,
                                                  float const (&vals)[K],
                                                  float const (&alpha)[kUnits * K],
                                                  float const (&weight)[kUnits * K]) {
  float const *const shared_s = reinterpret_cast<float const *>(c.smem + kCombineShared);
  int const row = m * 128 + c.tid;
  float const shared = bf16_round_rn(shared_s[u * kChunkRows + row]);
  float routed = 0.f;
#pragma unroll
  for (int s = 0; s < K; ++s)
    routed = fmaf(bf16_round_rn(vals[s] * alpha[u * K + s]), weight[u * K + s], routed);
  reinterpret_cast<uint16_t *>(c.smem + kExitStage)[u * kChunkRows + row] =
      uint16_t(bf16_bits_rn(shared + routed));
}
// Push phase p's records of both units: thread t handles unit t / 64, record
// 32p + (t % 64) / 2, and the two group ranks 2(t % 2), 2(t % 2) + 1 of the
// unit's group (this rank keeps its own unit's rows in the stage).
__device__ __forceinline__ void combine_push_phase(Context const &c, Args const &a, int role,
                                                   int phase) {
  static_assert(kUnits * 64 == 128 && GROUP_RANKS == 4);
  int const t = c.tid, u = t >> 6, h = t & 1;
  int const record = phase * 32 + ((t & 63) >> 1);
  uint32_t const epoch = c.comm_epoch, parity = epoch & 1u;
  uint32_t const *const w =
      reinterpret_cast<uint32_t const *>(c.smem + kExitStage + (u * kChunkRows + 6 * record) * 2);
  uint32_t const w0 = w[0], w1 = w[1], w2 = w[2];
#pragma unroll
  for (int g = 2 * h; g < 2 * h + 2; ++g) {
    int const q = u * GROUP_RANKS + g;
    if (q != a.rank)
      combine_st_rec(combine_record(a, q, parity, role, a.rank, record), w0, w1, w2, epoch);
  }
}
// Rank-ordered reduction of the own group's unit: thread t polls record t / 2
// of the seven peers and reduces rows 3t..3t+2 of the chunk (its half of the
// record), adds the residual and stores the outputs.
//
// Why the generation-equality poll always terminates and reads call-N data:
// sender r writes records for call N with parity N&1 and generation N into
// receiver q. The only other writes that ever land in that slab are r's calls
// N-2/N+2. Every rank receives this CTA's chunk from all seven peers, so r
// enters call N+2 only after its call N+1 poll observed q's call-N+1
// records, which q wrote after its call-N kernel fully exited; q's call-N
// reads of parity N&1 have then finished. Kernel boundaries on every rank are
// full fences, and the b128 record accesses are morally-strong relaxed
// atomics on the same location, so a call-N reader can only ever observe
// generation N-2 (stale, keeps polling) or N (correct) in its slab. The same
// argument covers the entry gather and router records.
//
// Completion: thread 0 of every routed CTA adds one to a monotonic arena
// counter; the final arrival (previous == comm_epoch*kRouted-1) publishes the
// ready epoch. The counter is never reset, so repeated calls and graph
// replays stay valid.
__device__ inline void combine_reduce_own(Context const &c, Args const &a, int role) {
  static_assert(WORLD == 8 && kUnits == GROUPS);
  int const tid = c.tid, own = group_of(a), row0 = chunk(role) * kChunkRows;
  uint32_t const epoch = c.comm_epoch, parity = epoch & 1u;
  int const record = tid >> 1;
  bool const low = (tid & 1) == 0;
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
  uint16_t const *const residual_s = reinterpret_cast<uint16_t const *>(c.smem + kCombineResidual);
  float residual[3];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    residual[i] = m3::bf16(residual_s[3 * tid + i]);
  uint32_t const *const w =
      reinterpret_cast<uint32_t const *>(c.smem + kExitStage + (own * kChunkRows + 6 * record) * 2);
  uint32_t const w0 = w[0], w1 = w[1], w2 = w[2];
  // Every remote entry is overwritten by its current generation before
  // pending becomes zero; only this rank retains its own staged rows.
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
  // Rows 6k..6k+2 (low thread) are {w0.lo, w0.hi, w1.lo}, rows 6k+3..6k+5
  // (high thread) {w1.hi, w2.lo, w2.hi}.
  uint32_t first[WORLD], second[WORLD];
#pragma unroll
  for (int q = 0; q < WORLD; ++q) {
    first[q] = low ? bits0[q] : __byte_perm(bits1[q], bits2[q], 0x5432);
    second[q] = low ? (bits1[q] & 0xffffu) : (bits2[q] >> 16);
  }
  uint32_t const r01 = combine_reduce_pair(first, residual[0], residual[1]);
  uint32_t const r2 = combine_reduce_pair(second, residual[2], residual[2]);
  uint16_t *const out = a.out + size_t(token_row(role)) * H + row0 + 3 * tid;
  out[0] = uint16_t(r01);
  out[1] = uint16_t(r01 >> 16);
  out[2] = uint16_t(r2);
  // The final arrival publishes the epoch after its own chunk's stores.
  // Kernel completion orders every chunk's stores before the next
  // invocation, the epoch's only reader.
  if (tid == 0 && arrival + 1u == epoch * uint32_t(kRouted))
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(a.ready[a.rank]), "r"(epoch)
                 : "memory");
}
} // namespace mega_moe_b2::kernels
