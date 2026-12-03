// HEAD persistent kernel (16 ranks, one launch of kGrid x kBlock per rank per call) and its host entry points.
#include "head_finish.cuh"

namespace m3 {

__shared__ uint32_t g_head_epoch;
__shared__ __align__(8) uint64_t g_head_ring_bars[2 * kRingSlots];

__global__ __launch_bounds__(kBlock, 1) void head_persistent(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t* smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];
  if (tid == 0) {
    uint32_t* ctr = reinterpret_cast<uint32_t*>(arena + arena::kEpoch) + cta;   // per-CTA launch counter (every CTA advances)
    const uint32_t e = *ctr + 1u;
    *ctr = e;
    g_head_epoch = e;
  }
  head::ring_init_barriers(g_head_ring_bars);               // producer warp 8 lanes 0..kRingSlots-1
  __syncthreads();
  const uint32_t epoch = g_head_epoch;
  const head::Ring ring = head::make_ring(smem, g_head_ring_bars);
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(kProducerRegs));
    // Each producer warp owns two consumer-warp streams. No producer waits
    // on a slot belonging to a different producer's stream.
    if (lane == 0) head::producer_main(args, cta, ring, warp - kConsumerWarps);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kConsumerRegs));
  head::norm_row(args, arena, epoch, 0, smem, tid, lane, warp);
  const bool last = head::gemv_cta(args, arena, epoch, cta, smem, tid, lane, warp, ring);
  if (last)
    head::finish_cta(args, arena, epoch, cta, smem, tid, lane, warp);
}

}  // namespace m3

extern "C" {
int m3_head_init(int device) {
  int prev = -1; cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess) return -1;
  if (cudaFuncSetAttribute(m3::head_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::head::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::head_persistent, m3::kBlock,
                                                m3::head::kDynamicSmemBytes);
  if (prev != device) cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
// One plain launch on the caller's stream per call; consecutive calls are ordered by the stream (no programmatic
// dependency between calls, see m3_abi.h).
int m3_launch_head(const m3::HeadArgs* args, cudaStream_t stream) {
  m3::head_persistent<<<m3::kGrid, m3::kBlock, m3::head::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_head_args_bytes() { return sizeof(m3::HeadArgs); }           // size of the argument block
size_t m3_head_pages_bytes() { return m3::kPagesBytes; }                // kV16 x kH x 2 bytes
int m3_head_form_draft() { return m3::kFormDraft ? 1 : 0; }
int m3_head_q() { return m3::kQ; }
}
