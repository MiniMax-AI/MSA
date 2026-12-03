// Rank-0 multi-request index kernel (TP7 stack): the persistent grid (kGrid = 148 CTAs of 384
// threads, one per SM), its initialization and the launch (programmatic dependent of the preceding
// MoE when the work flags carry kIndexChainIn).
#include "indexer_batch_body.cuh"
#include "kernel_entry.h"

static_assert(m3idxb::kGrid == m3ia::kGrid && m3idxb::kBlock == m3ia::kBlock &&
                  m3idxb::kGrid == m3batch::kGrid,
              "the index kernel runs the layer's persistent grid");

namespace m3idxb {

__global__
__launch_bounds__(kBlock,
                  1) void indexer_tp7_batch(const __grid_constant__ IndexerBatchLaunch launch) {
  extern __shared__ __align__(1024) uint8_t dyn[];
  // Two copies of one body (indexer_batch_body.cuh run<kFromLaunch>): the inline body::run<false>
  // (the split form's flags as constants) serves a split call - the stack's call of every layer but
  // the first; the out-of-line ztraced::run (the form read from the launch) serves every other
  // call. Both write the same outputs.
  if (!body::split_call(launch))
    ztraced::run(launch, dyn);
  else
    body::run<false>(launch, dyn);
  // Code placement: six bar.warp.sync (96 B, no effect on the results) behind the kernel body
  // shift the code addresses of the out-of-line functions laid out after it (the SCORE runs and
  // issuer, the TOPK selects, the owner tasks); this segment's performance depends on those
  // addresses. The layout is that of the CUDA 13.4 toolchain (namespace ztraced,
  // indexer_batch_body.cuh): renaming a __noinline__ function, changing code ahead of these
  // functions, or another compiler needs a performance re-check.
  asm volatile("bar.warp.sync -1;" ::: "memory");
  asm volatile("bar.warp.sync -1;" ::: "memory");
  asm volatile("bar.warp.sync -1;" ::: "memory");
  asm volatile("bar.warp.sync -1;" ::: "memory");
  asm volatile("bar.warp.sync -1;" ::: "memory");
  asm volatile("bar.warp.sync -1;" ::: "memory");
}

} // namespace m3idxb

// 0 when every SM of `device` holds one CTA of the kernel with its dynamic shared memory; -2 the
// device could not be selected or queried, or it refused the shared memory attribute; -4 the kGrid
// CTAs cannot be co-resident. The caller's current device is restored on every return.
extern "C" int tp7b_idx_init(int device) {
  int previous = 0;
  if (cudaGetDevice(&previous) != cudaSuccess)
    return -2;
  if (cudaSetDevice(device) != cudaSuccess) {
    cudaSetDevice(previous);
    return -2;
  }
  const uint32_t bytes = m3ia::kDynamicSmemBytes;
  int blocks = 0, sms = 0, rc = 0;
  if (cudaFuncSetAttribute(m3idxb::indexer_tp7_batch, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(bytes)) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, m3idxb::indexer_tp7_batch,
                                                    m3idxb::kBlock, bytes) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
    rc = -2;
  else if (blocks * sms < m3idxb::kGrid)
    rc = -4;
  cudaSetDevice(previous);
  return rc;
}

// One index launch on `stream`; a cudaError_t value.
extern "C" int tp7b_idx_launch(const m3idxb::IndexerBatchLaunch *launch, cudaStream_t stream) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3idxb::kGrid);
  config.blockDim = dim3(m3idxb::kBlock);
  config.dynamicSmemBytes = m3ia::kDynamicSmemBytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = (launch->work & m3idxb::kIndexChainIn) != 0 ? 1u : 0u;
  void *parameters[] = {const_cast<m3idxb::IndexerBatchLaunch *>(launch)};
  return int(cudaLaunchKernelExC(&config, (const void *)&m3idxb::indexer_tp7_batch, parameters));
}
