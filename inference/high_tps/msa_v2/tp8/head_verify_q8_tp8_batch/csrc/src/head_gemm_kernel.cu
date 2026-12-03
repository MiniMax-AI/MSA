// The request-table verify head (8-rank build): HEAD NORM -> tensor-core shard GEMM -> FINISH, with
// two intra-call programmatic dependencies. The host interface is m3_head_* below (HeadArgs and the
// arena: m3_abi.h); the shard stream is a tcgen05 BF16 GEMM over the call's rows (head_gemm.cuh).
#include "head_entry.h"
#include "head_finish.cuh"
#include "head_gemm.cuh"

namespace m3 {

// NORM: CTA t normalizes row t of the call (the grid covers rows_cap rows; CTAs beyond the call's
// rows leave). CTA 0 counts the call (the GEMM's epoch): the previous call's chain completed before
// this launch (no programmatic attribute). 16 bytes of static shared memory and no dynamic: NORM
// CTAs leave room for the GEMM CTAs, which start under them.
__global__ __launch_bounds__(128, 1) void head_norm(const __grid_constant__ HeadArgs args) {
  __shared__ float red[4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
  uint8_t *arena = args.peers[args.rank];
  if (row == 0 && tid == 0) {
    uint32_t *calls = reinterpret_cast<uint32_t *>(arena + gemm::kEpochWordOff);
    *calls = *calls + 1u;
  }
  if (row >= call_requests(args) * kQ)
    return;
  gemm::norm_row(args, arena, row, red, tid, lane, warp);
}

__global__ __launch_bounds__(gemm::kGemmThreads,
                             1) void head_gemm(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(1024) uint8_t gemm_dyn[];
  gemm::gemm_cta(args, gemm_dyn);
}

// FINISH: CTA b serves request slot b of the call (the grid covers rows_cap / kQ requests; CTAs
// beyond the call's requests leave).
__global__ __launch_bounds__(kConsumerThreads,
                             1) void head_finish_pdl(const __grid_constant__ HeadArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, slot = blockIdx.x;
  if (slot >= call_requests(args))
    return;
  const int rid = call_request_id(args, slot);
  const int row = slot * kQ + warp; // the row of the call this warp finishes
  uint8_t *arena = args.peers[args.rank];
  // Each row warp exclusively owns one epoch word. No same-call predecessor accesses these words,
  // so its RMW can overlap the GEMM.
  uint32_t epoch = 0;
  if (lane == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpoch) + row;
    epoch = *ctr + 1u;
    *ctr = epoch;
  }
  epoch = __shfl_sync(0xffffffffu, epoch, 0);
  const uint32_t *row_keys =
      reinterpret_cast<const uint32_t *>(arena + arena::local_cta_off(row, 0));
  uint8_t *send_rec = nullptr;
  if (lane < kPeersPerWarp * kQ) {
    const int peer = warp + (lane / kQ) * kConsumerWarps; // warp w serves peers w, w + 8, ...
    const int out_rc = lane % kQ;
    if (peer != args.rank)
      send_rec = args.peers[peer] + arena::inbox_off(epoch, args.rank, slot * kQ + out_rc);
  }
  const uint8_t *recv_rec = nullptr;
  if (lane < kWorld && lane != args.rank)
    recv_rec = arena + arena::inbox_off(epoch, lane, row);
  int32_t override_live = 0;
  uint32_t replay_draft = 0;
  if (warp == 0) {
    if (lane == 0)
      override_live = args.accept_override[rid];
    if (lane < kVerifyTokens - 1)
      replay_draft = uint32_t(args.draft_tokens[rid * kVerifyTokens + lane + 1]);
  }
  cudaGridDependencySynchronize(); // every private-key reader acquires the completed GEMM grid
  head::finish_cta(args, arena, epoch, dyn, tid, lane, warp, slot, rid, row_keys, send_rec,
                   recv_rec, override_live, replay_draft);
}

// One call: NORM over rows_cap rows (args->rows, a multiple of kQ covering the call's kQ B rows),
// the GEMM on kGrid CTAs, FINISH over rows_cap / kQ requests.
int launch_head_chain(const HeadArgs *args, cudaStream_t stream) {
  head_norm<<<args->rows, 128, 0, stream>>>(*args);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess)
    return int(status);

  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid, 1, 1);
  config.blockDim = dim3(gemm::kGemmThreads, 1, 1);
  config.dynamicSmemBytes = gemm::kGemmSmemBytes;
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = 1;
  status = cudaLaunchKernelEx(&config, head_gemm, *args);
  if (status != cudaSuccess)
    return int(status);
  config.gridDim = dim3(args->rows / kQ, 1, 1);
  config.blockDim = dim3(kConsumerThreads, 1, 1);
  config.dynamicSmemBytes = head::kScratchBytes;
  return int(cudaLaunchKernelEx(&config, head_finish_pdl, *args));
}

} // namespace m3

extern "C" {
// 0 when every SM of `device` holds one GEMM CTA with its dynamic shared memory and FINISH CTAs
// fit; -2 the device could not be selected or queried, or it refused the shared memory attribute;
// -4 the kGrid GEMM CTAs cannot be co-resident. The caller's current device is restored on every
// path.
int m3_head_init(int device) {
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0, tail_per_sm = 0, rc = 0;
  if (cudaFuncSetAttribute(m3::head_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(m3::gemm::kGemmSmemBytes)) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::head_gemm, m3::gemm::kGemmThreads,
                                                    m3::gemm::kGemmSmemBytes) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&tail_per_sm, m3::head_finish_pdl,
                                                    m3::kConsumerThreads,
                                                    m3::head::kScratchBytes) != cudaSuccess)
    rc = -2;
  else if (per_sm < 1 || per_sm * sms < m3::kGrid || tail_per_sm < 1)
    rc = -4;
  cudaSetDevice(prev);
  return rc;
}
int m3_launch_head(const m3::HeadArgs *args, cudaStream_t stream) {
  return m3::launch_head_chain(args, stream);
}
size_t m3_head_pages_bytes() {
  return m3::gemm::kWeightBytes;
} // the packed weight blocks: kV16 x kH x 2 bytes
size_t m3_head_carry_bytes() {
  return m3::gemm::kPartialBytes;
} // the split-K partial scratch (HeadArgs::carry)
}
