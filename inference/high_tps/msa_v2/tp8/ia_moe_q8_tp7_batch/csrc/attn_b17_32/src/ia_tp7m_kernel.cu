// Multi-request TP7 attention kernel (ranks 1..7 of the TP7 stack): the persistent grid (kGrid =
// 148 CTAs of 384 threads, one per SM), its initialization and the launch (programmatic dependent
// of the preceding MoE when the flags carry kIaChained). The phases are defined by their headers
// (ia_tp7m_body.cuh lists the order and the hand-offs).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_norm.cuh"
#include "ia_tp7m_proj.cuh"
#include "ia_tp7m_qkfin.cuh"
#include "kernel_entry.h"

#include "ia_tp7m_item_phase.cuh"
#include "ia_tp7m_oproj_phase.cuh"

namespace m3ia {
namespace tp7m {

// Launched as 74 clusters of two CTAs (2 k, 2 k + 1): the kernel uses no cluster feature (no
// distributed shared memory, cluster barrier, multicast or remote mbarrier); the attribute only
// changes the CTAs' placement on the SMs (a cluster's two CTAs on two SMs of one GPC). All 74
// clusters must be co-resident (persistent grid): on the full 148-SM B300 (74 TPCs of two SMs,
// every GPC an even SM count) they are.
__global__ __cluster_dims__(2, 1, 1)
    __launch_bounds__(kBlock, 1) void ia_tp7m(const __grid_constant__ MegaArgs ix,
                                              const __grid_constant__ MegaArgs ir, int flags) {
  extern __shared__ __align__(1024) uint8_t dyn[];
  attention_body(ix, ir, flags, dyn);
}

} // namespace tp7m
} // namespace m3ia

// 0 when every SM of `device` holds one CTA of the kernel with its dynamic shared memory and the
// kGrid / 2 two-CTA clusters can be resident at once; -2 the device could not be selected or
// queried, or it refused the shared memory attribute; -4 the CTAs or the clusters cannot be
// co-resident. The caller's current device is restored on every path.
extern "C" int tp7b_attn_init(int device) {
  int prev = 0;
  if (cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
    return -2;
  const uint32_t bytes = m3ia::kDynamicSmemBytes;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3ia::kGrid);
  config.blockDim = dim3(m3ia::kBlock);
  config.dynamicSmemBytes = bytes;
  int blocks = 0, sms = 0, clusters = 0, rc = 0;
  if (cudaFuncSetAttribute(m3ia::tp7m::ia_tp7m, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(bytes)) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, m3ia::tp7m::ia_tp7m, m3ia::kBlock,
                                                    bytes) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaOccupancyMaxActiveClusters(&clusters, m3ia::tp7m::ia_tp7m, &config) != cudaSuccess)
    rc = -2;
  else if (blocks * sms < m3ia::kGrid || 2 * clusters < m3ia::kGrid)
    rc = -4;
  cudaSetDevice(prev);
  return rc;
}

// One attention launch on `stream` with the layer's main and tail arguments; a cudaError_t value.
extern "C" int tp7b_attn_launch(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags,
                                cudaStream_t stream) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3ia::kGrid);
  config.blockDim = dim3(m3ia::kBlock);
  config.dynamicSmemBytes = m3ia::kDynamicSmemBytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = (flags & m3ia::kIaChained) != 0 ? 1u : 0u;
  void *parameters[] = {const_cast<m3ia::MegaArgs *>(ix), const_cast<m3ia::MegaArgs *>(ir), &flags};
  return int(cudaLaunchKernelExC(&config, (const void *)&m3ia::tp7m::ia_tp7m, parameters));
}
