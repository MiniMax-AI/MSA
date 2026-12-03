// HEAD NORM -> shard stream -> FINISH, with two intra-call programmatic dependencies.
#include "head_finish.cuh"

namespace m3 {

__shared__ __align__(8) uint64_t g_head_ring_bars[2 * kRingSlots];

__global__ __launch_bounds__(128, 1) void head_norm(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
  head::norm_row(args, args.peers[args.rank], 0, row, dyn, tid, lane, warp);
}

__global__ __launch_bounds__(kBlock, 1) void head_persistent(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t* smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];
  head::ring_init_barriers(g_head_ring_bars);               // producer warp 8 lanes 0..kRingSlots-1
  __syncthreads();
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();  // schedule FINISH under the HBM stream; its wait still requires the complete head_persistent grid
  const head::Ring ring = head::make_ring(smem, g_head_ring_bars);
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(kProducerRegs));
    if (tid == kConsumerThreads) head::producer_main(args, cta, ring);   // weights are static: streams from kernel entry
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kConsumerRegs));
  head::gemv_cta(args, arena, cta, smem, tid, lane, warp, ring);
}

__global__ __launch_bounds__(kConsumerThreads, 1) void head_finish_pdl(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];
  // Each row warp exclusively owns one epoch word. No same-call predecessor accesses these words, so its RMW can overlap head_persistent.
  uint32_t epoch = 0;
  if (lane == 0) {
    uint32_t* ctr = reinterpret_cast<uint32_t*>(arena + arena::kEpoch) + warp;
    epoch = *ctr + 1u;
    *ctr = epoch;
  }
  epoch = __shfl_sync(0xffffffffu, epoch, 0);

  // Stage all input-only/control and address work while head_persistent is still running. These pointers are not dereferenced
  // until after the completed-grid acquire; draft/override are public inputs and may be read in the PDL prologue.
  const uint32_t* row_keys = reinterpret_cast<const uint32_t*>(arena + arena::local_cta_off(warp, 0));
  uint8_t* send_rec = nullptr;
  if (lane < kPeersPerWarp * kQ) {
    const int peer = warp + (lane / kQ) * kConsumerWarps; // warp w serves peers w, w + 8, ...
    const int out_rc = lane % kQ;
    if (peer != args.rank)
      send_rec = args.peers[peer] + arena::inbox_off(epoch, args.rank, out_rc);
  }
  const uint8_t* recv_rec = nullptr;
  if (lane < kWorld && lane != args.rank)
    recv_rec = arena + arena::inbox_off(epoch, lane, warp);
  int32_t override_live = 0;
  uint32_t replay_draft = 0;
  if constexpr (!kFormDraft) {
    if (warp == 0) {
      if (lane == 0) override_live = *args.accept_override;
      if (lane < kVerifyTokens - 1) replay_draft = uint32_t(args.draft_tokens[lane + 1]);
    }
  }
  cudaGridDependencySynchronize();                         // every private-key reader acquires the completed body grid
  head::finish_cta(args, arena, epoch, dyn, tid, lane, warp, row_keys, send_rec, recv_rec,
                   override_live, replay_draft);
}

int launch_head_chain(const HeadArgs* args, cudaStream_t stream) {
  head_norm<<<kQ, 128, head::kScratchBytes, stream>>>(*args);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return int(status);

  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid, 1, 1);
  config.blockDim = dim3(kBlock, 1, 1);
  config.dynamicSmemBytes = head::kDynamicSmemBytes;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = 1;
  status = cudaLaunchKernelEx(&config, head_persistent, *args);
  if (status != cudaSuccess) return int(status);
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(kConsumerThreads, 1, 1);
  config.dynamicSmemBytes = head::kScratchBytes;
  return int(cudaLaunchKernelEx(&config, head_finish_pdl, *args));
}

}  // namespace m3

extern "C" {
int m3_head_init(int device) {
  int prev = -1; cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess) return -1;
  if (cudaFuncSetAttribute(m3::head_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::head::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0, tail_per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::head_persistent, m3::kBlock,
                                                m3::head::kDynamicSmemBytes);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tail_per_sm, m3::head_finish_pdl,
                                                m3::kConsumerThreads, m3::head::kScratchBytes);
  if (prev != device) cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid && tail_per_sm >= 1) ? 0 : -4;
}
int m3_launch_head(const m3::HeadArgs* args, cudaStream_t stream) {
  return m3::launch_head_chain(args, stream);
}
size_t m3_head_args_bytes() { return sizeof(m3::HeadArgs); }           // size of the argument block
size_t m3_head_pages_bytes() { return m3::kPagesBytes; }                // kV16 x kH x 2 bytes
int m3_head_form_draft() { return m3::kFormDraft ? 1 : 0; }
int m3_head_q() { return m3::kQ; }
}
