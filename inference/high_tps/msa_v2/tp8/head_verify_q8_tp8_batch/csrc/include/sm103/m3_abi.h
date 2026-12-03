// M4 verify-step head (Q = 8 rows per request): final Gemma norm + vocab-sharded BF16 lm_head +
// rank-ordered top-1 + greedy verify-accept per request. Shared host/device ABI of the three-kernel
// programmatic chain per rank (launch geometry, epochs, 8-B exchange records, arena). The numerics
// rules are stated at the OP bodies (head_gemm.cuh, head_finish.cuh). Compile-time parameters:
// M3_WORLD ranks, M3_GRID CTAs (one per SM) and M3_HEAD_BCAP, the requests one call serves at most;
// this package builds 8 ranks of one 8x B300 node, 148 CTAs and 64 requests (the caller's request
// table, the request count of a call being a device word). Everything below derives from them.
#pragma once
#include <cuda_runtime.h>

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#ifndef M3_WORLD
#define M3_WORLD 8
#endif
#ifndef M3_GRID
#define M3_GRID 148
#endif
#ifndef M3_HEAD_BCAP
#define M3_HEAD_BCAP 64
#endif

namespace m3 {

// ---------------------------------------------------------------------------
// Launch geometry: one programmatic chain of three launches per rank per call -- head_norm (rows x
// 128), head_gemm (kGrid x gemm::kGemmThreads; the two launches after the first carry the
// programmatic stream-serialization attribute), head_finish_pdl (requests x kConsumerThreads); no
// clusters (head_gemm_kernel.cu).
// ---------------------------------------------------------------------------
constexpr int kGrid = M3_GRID; // persistent grid (one CTA per SM: 148 on B300)
constexpr int kConsumerWarps = 8;                     // FINISH: one warp per row of the request
constexpr int kConsumerThreads = kConsumerWarps * 32; // 256
constexpr int kWorld = M3_WORLD; // ranks of the tensor-parallel group (contiguous vocab shards)
static_assert(kWorld == 8, "the head is built for 8 ranks");
constexpr int kPeersPerWarp =
    kWorld / kConsumerWarps; // FINISH: warp w publishes to peers w, w + 8, ... (one at 8 ranks)
static_assert(kPeersPerWarp * kConsumerWarps == kWorld && kPeersPerWarp * 8 <= 32,
              "one FINISH lane per (peer, row)");

// ---------------------------------------------------------------------------
// Model geometry
// ---------------------------------------------------------------------------
constexpr int kQ = 8;            // rows of one request (the verify step's eight tokens)
constexpr int kVerifyTokens = 8; // draft_tokens length per request = the accept chain length
constexpr int kBatchCap =
    M3_HEAD_BCAP; // requests of one call the build serves (the call's count is a device word)
constexpr int kRowsCap =
    kQ * kBatchCap; // rows of one call: kQ per request, request b owning rows [kQ b, kQ b + kQ)
static_assert(kBatchCap >= 2 && kBatchCap <= 64, "request capacity of the request-table build");
constexpr int kMinRequests = 2;        // a step of one request is served by the single-request head
constexpr int kH = 7168;               // hidden
constexpr float kRmsNormEps = 1.0e-6f; // rms_norm_eps
// vocab_size 200064 is a compile-time parameter (change kVocab and rebuild; everything below
// derives from it). Placement: vocab padded to a multiple of 64, contiguous per-rank ranges of V16
// = Vp / kWorld rows; ids >= kVocab (padding rows) never win.
constexpr int kVocab = 200064;
constexpr int kVocabPad = 64;
constexpr int kVocabPadded = ((kVocab + kVocabPad - 1) / kVocabPad) * kVocabPad; // 200064
static_assert(kVocabPadded % kWorld == 0, "padded vocab must split into kWorld shards");
constexpr int kV16 =
    kVocabPadded / kWorld; // 25008 lm_head rows per rank; row j of rank r is vocab id r * kV16 + j

// Packed rank-local key (head_ops.cuh packed_local_top1): [31:kLocalIdBits+1] the 16-bit order of
// the BF16 value, [kLocalIdBits:1] kLocalIdMask - local row, [0] the negative-zero flag. The
// local-id field is as wide as the shard needs (15 bits for 25008 rows), so the
// 16 + kLocalIdBits + 1 bits fit one u32. The cross-rank key (head_finish.cuh
// packed_cross_rank_top1) keeps the order above kRankBits reversed-rank bits.
__host__ __device__ constexpr int bits_for(int n) { return n <= 1 ? 0 : 1 + bits_for((n + 1) / 2); }
constexpr int kLocalIdBits = bits_for(kV16); // 15
constexpr uint32_t kLocalIdMask = (1u << kLocalIdBits) - 1u;
constexpr int kRankBits = bits_for(kWorld); // 3
static_assert(kV16 <= int(kLocalIdMask) + 1 && 16 + kLocalIdBits + 1 <= 32,
              "the local key holds order, local id and sign");
static_assert((1 << kRankBits) == kWorld, "kWorld is a power of two");

// ---------------------------------------------------------------------------
// Records: aligned 8 B {packed rank-local key, epoch}, st/ld.relaxed.sys.b64. Source rank is
// implicit in the inbox. Private CTA keys are u32 ordered-BF16/local-id winners, published by the
// completion of the head_gemm grid.
// ---------------------------------------------------------------------------
constexpr int kRecBytes = 8;

// ---------------------------------------------------------------------------
// Per-rank arena (one CUDA IPC allocation, mapped by every peer). Byte offsets; the regions
// sized by the call's rows use the build's capacity kRowsCap. Bytes [0, kEpoch) are unused.
// ---------------------------------------------------------------------------
namespace arena {
__host__ __device__ constexpr size_t round_up(size_t bytes, size_t unit) {
  return (bytes + unit - 1) / unit * unit;
}
constexpr size_t kEpoch = 0x002000; // u32[kRowsCap] FINISH-row epoch counters
// u32[64]: word 0 counts the calls (head_norm increments it once per call, the GEMM reads it as the
// call's epoch: head_gemm_layout.h kEpochWordOff); words 1 .. 63 are unused.
constexpr size_t kStamps = 0x003000;
constexpr size_t kBImg = 0x004000; // the normalized-row image NORM writes (head_gemm_layout.h)
constexpr size_t kBImgBytes = size_t(kRowsCap) * kH * 2;
constexpr size_t kLocal =
    round_up(kBImg + kBImgBytes, 0x1000); // u32[kRowsCap row][kGrid] private CTA winners
constexpr size_t kInbox = round_up(kLocal + size_t(kRowsCap) * kGrid * 4,
                                   0x1000); // [2 parity][kWorld src][kRowsCap row] x 8 B records
constexpr size_t kArenaBytes = round_up(kInbox + size_t(2) * kWorld * kRowsCap * kRecBytes,
                                        size_t(1) << 21); // 8 MiB at 64 requests
static_assert(kEpoch + size_t(kRowsCap) * 4 <= kStamps && kStamps + 64 * 4 <= kBImg,
              "epoch counters and stamps fit");
static_assert(kBImg + kBImgBytes <= kLocal, "the row image fits");
static_assert(kLocal + size_t(kRowsCap) * kGrid * 4 <= kInbox, "private CTA keys fit");
static_assert(kInbox + size_t(2) * kWorld * kRowsCap * kRecBytes <= kArenaBytes, "inbox fits");
__host__ __device__ constexpr size_t local_cta_off(int row, int cta) {
  return kLocal + (size_t(row) * kGrid + cta) * 4;
}
__host__ __device__ constexpr size_t inbox_off(uint32_t epoch, int src, int row) {
  return kInbox + ((size_t(epoch & 1u) * kWorld + src) * kRowsCap + row) * kRecBytes;
}
} // namespace arena

// ---------------------------------------------------------------------------
// Kernel arguments: hidden (x), residual, norm_gamma, lm_head weight blocks (packed by plan), the
// request table (num_requests, slots), draft_tokens, accept_override -> target_predict, accept_len,
// hidden_norm, top_logit. Device words are read on the device (graph-replay safe); num_requests
// and slots are required. The call's rows are [0, kQ B) with B = *num_requests; request slot b
// (rows [kQ b, kQ b + kQ)) is request id slots[b], which indexes draft_tokens, accept_override and
// accept_len.
// ---------------------------------------------------------------------------
struct HeadArgs {
  int rank;
  int rows;               // rows_cap of the call: the NORM grid, a multiple of kQ and >= kQ B
  uint8_t *peers[kWorld]; // arena bases (peers[rank] == local)
  const __nv_bfloat16 *x; // [kRowsCap][kH] hidden
  const __nv_bfloat16 *residual; // [kRowsCap][kH]
  const __nv_bfloat16 *gamma;    // [kH] raw Gemma weight of the final norm (applied as 1 + gamma)
  const uint8_t *pages;        // the lm_head shard as the GEMM's weight blocks (head_gemm_layout.h)
  const int32_t *num_requests; // [1] device word B
  const int32_t *slots;        // [kBatchCap] request id of every slot
  const int32_t *draft_tokens; // [kBatchCap][8] by request id = [bonus, d1..d7]
  const int32_t *accept_override; // [kBatchCap] by request id, 0 = greedy compare, k in [1, 8] =
                                  // accept exactly k
  int32_t
      *predict; // [kRowsCap] target_predict (row-major): the global argmax, identical on all ranks
  int32_t *accept_len;        // [kBatchCap] by request id
  __nv_bfloat16 *hidden_norm; // [kRowsCap][kH] normalized live rows (bit-identical on all ranks)
  float *top_logit;           // [kRowsCap] FP32(B(logit[row, predict[row]]))
  float4 *carry;              // split-K partial scratch of the shard GEMM (head_gemm_layout.h)
};
static_assert(sizeof(HeadArgs) == 112 + 8 * kWorld, "HeadArgs ABI");
__device__ __forceinline__ int call_requests(const HeadArgs &a) { return *a.num_requests; }
__device__ __forceinline__ int call_request_id(const HeadArgs &a, int slot) {
  return a.slots[slot];
}

} // namespace m3
