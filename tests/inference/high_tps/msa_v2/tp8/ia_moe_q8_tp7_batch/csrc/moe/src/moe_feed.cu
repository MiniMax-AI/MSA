// Test-only predecessor of the MoE kernel when the MoE layer runs on its own: it does what the
// layer's receive call (the attention kernel on ranks 1..7, the index kernel on rank 0) does for
// the MoE kernel. It writes the call's token and request counts into the request table, advances
// the epoch and the use count of the request count in both arenas, publishes the attention output
// rows as the all-gather records of the owners (the owner geometry of the kernel root it is built
// with: segment.h, ia_m3_abi.h AttnOwners) and arrives on the X-ready lines.
#include "moe_m3_sync.cuh"
#include "segment.h"

namespace m3moe {
namespace {

using FeedOwners = ia::AttnOwners<ia::attn_owner_count(m3batch::seg::kThisSegment)>;

// One block of kGrid threads, one CTA's words each (ia_m3_abi.h, "Epochs and use counts"):
//   e = ld(IA kEpochAttn[cta]) + 1, u = ld(IA epoch_b_off(B)[cta]) + 1, stored into both arenas.
// use_epoch != 0 stores e instead of u into the use-count words of both arenas: the defect where a
// predecessor writes the epoch value into epoch_b(B) (the X-ready targets then exceed the lines'
// arrivals once B has changed, and the MoE kernel waits forever).
__global__ void feed_advance_kernel(m3batch::RequestTableTp7 *__restrict__ requests,
                                    uint8_t *__restrict__ ia_arena, uint8_t *__restrict__ moe_arena,
                                    int tokens, int b, int use_epoch) {
  const int i = int(threadIdx.x);
  if (i == 0) {
    requests->n_tokens = tokens;
    requests->n_requests = b;
  }
  if (i < kGrid) {
    uint32_t *ia_e = reinterpret_cast<uint32_t *>(ia_arena + ia::kEpochAttn) + i;
    uint32_t *ia_u = reinterpret_cast<uint32_t *>(ia_arena + ia::epoch_b_off(b)) + i;
    const uint32_t e = *ia_e + 1u;
    const uint32_t u = use_epoch != 0 ? e : *ia_u + 1u;
    *ia_e = e;
    *ia_u = u;
    reinterpret_cast<uint32_t *>(moe_arena + arena::kEpochMoe)[i] = e;
    reinterpret_cast<uint32_t *>(moe_arena + arena::epoch_b_off(b))[i] = u;
  }
}

// One attention output row per (owner, token): record 6 g + p of owner o's token row holds elements
// row0(o) + 32 g + 6 p .. + 5 (p < 5) or + 1 (p = 5) of attn_out[tok], tagged with the call epoch,
// in bank epoch & 1 of the IA arena's inbox2. Then x_ready_arrivals(tokens) arrivals on each of the
// four X-ready replica lines of the request count's counter set (the producers' 2 N per call; the
// lines accumulate over the calls of that count).
__global__ void feed_records_kernel(uint8_t *__restrict__ ia_arena,
                                    const __nv_bfloat16 *__restrict__ attn_out, int tokens, int b) {
  const uint32_t epoch = *reinterpret_cast<const volatile uint32_t *>(ia_arena + ia::kEpochAttn);
  constexpr int kRecs = FeedOwners::kAgRecPerTok;
  const int total = FeedOwners::kCount * tokens * kRecs;
  const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (i < total) {
    const int owner = FeedOwners::kFirst + i / (tokens * kRecs), rem = i % (tokens * kRecs);
    const int tok = rem / kRecs, rec = rem % kRecs;
    const int g = rec / ia::kAgRecPerGroup, part = rec % ia::kAgRecPerGroup;
    const int elem = FeedOwners::row0(owner) + g * 32 + part * 6;
    const uint16_t *row = reinterpret_cast<const uint16_t *>(attn_out) + size_t(tok) * kH;
    uint32_t w[3] = {0u, 0u, 0u};
    const int n = part == ia::kAgRecPerGroup - 1 ? 1 : 3;
    for (int k = 0; k < n; ++k)
      w[k] = uint32_t(row[elem + 2 * k]) | (uint32_t(row[elem + 2 * k + 1]) << 16);
    st_rec(ia_arena + FeedOwners::inbox2_off(epoch, owner, tok, rec), w[0], w[1], w[2], epoch);
  }
  // The records of this thread's block precede its arrival; the arrival of block 0 follows only
  // block 0's records, which is enough: the MoE kernel polls every record on its epoch tag.
  if (blockIdx.x == 0 && threadIdx.x < unsigned(ia::kCntReps)) {
    uint32_t *line = reinterpret_cast<uint32_t *>(
        ia_arena + ia::counter_set_off(b) +
        size_t(ia::cnt_rep(ia::kCntXqAttnReady, int(threadIdx.x))) * ia::kCounterLine);
    red_release_gpu_add(line, ia::x_ready_arrivals(tokens));
  }
}

} // namespace
} // namespace m3moe

extern "C" {

// The predecessor side of one call of `tokens` rows (B = tokens / 8 requests, 1 <= B <= 64):
// mode 0 advances the use count of B; mode 1 writes the epoch value into it (negative control).
int tp7b_moe_feed(void *requests, void *ia_arena, void *moe_arena, const void *attn_out, int tokens,
                  int mode, cudaStream_t stream) {
  using namespace m3moe;
  const int b = tokens / m3batch::kTokensPerRequest;
  if (!m3batch::table_shape_valid(tokens, b) || (mode != 0 && mode != 1))
    return int(cudaErrorInvalidValue);
  feed_advance_kernel<<<1, kGrid, 0, stream>>>(static_cast<m3batch::RequestTableTp7 *>(requests),
                                               static_cast<uint8_t *>(ia_arena),
                                               static_cast<uint8_t *>(moe_arena), tokens, b, mode);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    return int(e);
  const int total = FeedOwners::kCount * tokens * FeedOwners::kAgRecPerTok;
  feed_records_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      static_cast<uint8_t *>(ia_arena), static_cast<const __nv_bfloat16 *>(attn_out), tokens, b);
  return int(cudaGetLastError());
}
}
