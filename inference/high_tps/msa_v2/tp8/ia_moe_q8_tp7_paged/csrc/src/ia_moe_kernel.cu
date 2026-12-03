// Dedicated rank0 indexer + seven attention workers; every rank runs TP8 MoE.
// An attention launch executes two 16-head panels, with 16 and 2/3 active heads.
// FP32 panel partials combine before the BF16 rank-publication boundary.
// All 148 CTAs rendezvous between panels and before acknowledging selection use.
// Selection publication has separate system release/acquire ready and ACK words.
// Intermediate consumers read MoE packets; only the final MoE materializes public outputs.
#include "fused.cuh"
#include "indexer_bridge.h"

#include "ia_dcp8_attn.cuh"
#include "ia_tp7_merged.cuh"

namespace iamoe {

constexpr uint32_t kIaSmemBytes = m3ia::kDynamicSmemBytes;

// IA kernel of every rank: the attention half of layer ir and / or the index half of layer ix
// (flags, kIa*). The instance's shape: the compile-time single-request shape (ia_shape.cuh).
using IaShape = m3ia::ShapeC<m3ia::kQ>;
__global__ __launch_bounds__(kFusedThreads,
                             1) void ia_q8_dcp8(const __grid_constant__ m3ia::MegaArgs ix,
                                                const __grid_constant__ m3ia::MegaArgs ir,
                                                int flags) {
  extern __shared__ __align__(128) uint8_t dyn[];
  if (blockIdx.x == 0 && threadIdx.x == 0)
    m3ia::check_single_request(ix);
  m3ia::attn_dcp8_body<IaShape>(ix, ix, flags, dyn);
  __threadfence();
  __syncthreads();
  const uint32_t epoch = m3ia::ld_relaxed_gpu(
      reinterpret_cast<const uint32_t *>(ix.peers[ix.rank] + m3ia::arena::kEpochAttn) + blockIdx.x);
  if (threadIdx.x == 0) {
    atomicAdd(ix.panel_barrier, 1u);
    while (m3ia::ld_relaxed_gpu(ix.panel_barrier) < uint32_t(m3ia::kGrid) * (2u * epoch - 1u))
      __nanosleep(32);
    m3ia::fence_acquire_gpu();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int j = 0; j < 2 * m3ia::kRingSlots; ++j)
      m3ia::mbar_inval(m3ia::smem_u32(m3ia::g_ring_bars + j));
    for (int j = 0; j < m3ia::attn::kQkMaxItems; ++j)
      m3ia::mbar_inval(m3ia::smem_u32(m3ia::g_xq_bar + j));
    m3ia::mbar_inval(m3ia::smem_u32(&m3ia::g_otmem_bar));
    if (blockIdx.x < m3ia::kQ * m3ia::proj::kNormAttnSlices)
      for (int j = 0; j < 2; ++j)
        m3ia::mbar_inval(m3ia::smem_u32(m3ia::g_norm_bar + j));
  }
  __syncthreads();
  m3ia::attn_dcp8_body<IaShape>(ir, ir, flags, dyn);
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(ix.panel_barrier, 1u);
    while (m3ia::ld_relaxed_gpu(ix.panel_barrier) < uint32_t(m3ia::kGrid) * 2u * epoch)
      __nanosleep(32);
    m3ia::fence_acquire_gpu();
  }
  __syncthreads();
  if (blockIdx.x == 0 && threadIdx.x == 0)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ix.selection_ack), "r"(epoch)
                 : "memory");
}

// Single-pass form (m3ia::tp7): the main panel ix and the tail panel ir's active heads in one
// schedule; the selection ACK follows the last CTA's plan instead of a closing rendezvous.
__global__ __launch_bounds__(kFusedThreads,
                             1) void ia_q8_tp7_merged(const __grid_constant__ m3ia::MegaArgs ix,
                                                      const __grid_constant__ m3ia::MegaArgs ir,
                                                      int flags) {
  extern __shared__ __align__(128) uint8_t dyn[];
  if (blockIdx.x == 0 && threadIdx.x == 0)
    m3ia::check_single_request(ir);
  m3ia::tp7::attn_tp7_merged_body<IaShape>(ix, ir, flags, dyn);
}

// The same single-pass form for launches without kIaChained (the standalone schedule): the chained
// NORM / grid-wait paths are compiled out.
__global__ __launch_bounds__(kFusedThreads, 1) void ia_q8_tp7_merged_standalone(
    const __grid_constant__ m3ia::MegaArgs ix, const __grid_constant__ m3ia::MegaArgs ir,
    int flags) {
  extern __shared__ __align__(128) uint8_t dyn[];
  if (blockIdx.x == 0 && threadIdx.x == 0)
    m3ia::check_single_request(ir);
  m3ia::tp7::attn_tp7_merged_body<IaShape, false>(ix, ir, flags, dyn);
}

template <typename Kernel> int set_smem(Kernel kernel, uint32_t bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) ==
                 cudaSuccess
             ? 0
             : -2;
}

template <typename Kernel> bool co_resident(Kernel kernel, uint32_t bytes, int sms) {
  int per_sm = 0;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kFusedThreads, bytes) ==
             cudaSuccess &&
         per_sm * sms >= m3ia::kGrid;
}

} // namespace iamoe

extern "C" {

int tp7_attention_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  using namespace iamoe;
  int rc = set_smem(ia_q8_dcp8, kIaSmemBytes);
  if (!rc)
    rc = set_smem(ia_q8_tp7_merged, kIaSmemBytes);
  if (!rc)
    rc = set_smem(ia_q8_tp7_merged_standalone, kIaSmemBytes);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (!rc && (!co_resident(ia_q8_dcp8, kIaSmemBytes, sms) ||
              !co_resident(ia_q8_tp7_merged, kIaSmemBytes, sms) ||
              !co_resident(ia_q8_tp7_merged_standalone, kIaSmemBytes, sms)))
    rc = -4;
  if (prev != device)
    cudaSetDevice(prev);
  return rc;
}

// One IA launch: ix = the arguments of the layer whose index half runs (kIaHasIdx), ir = those of
// the layer whose attention half runs (kIaHasRest); chain_in != 0 makes the kernel the programmatic
// dependent of its predecessor. moe_ag: the predecessor MoE's arena (kIaChained: the attention NORM
// decodes its packets and acquires its stamps; the index half's NORM reads the same MoE's residual
// rows, and its hidden rows when the layer has no lookahead).
int iamoe_q8_launch_ia(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags, int chain_in,
                       cudaStream_t stream, const uint8_t *moe_ag) {
  using namespace iamoe;
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(m3ia::kGrid);
  cfg.blockDim = dim3(kFusedThreads);
  cfg.stream = stream;
  cfg.attrs = pdl;
  cfg.dynamicSmemBytes = kIaSmemBytes;
  cfg.numAttrs = chain_in != 0 ? 1u : 0u;
  // Both argument blocks are attention panels with independently packed weights.
  m3ia::MegaArgs x = *ix, r = *ir;
  x.moe_ag = moe_ag;
  r.moe_ag = moe_ag;
  int f = flags;
  void *params[] = {&x, &r, &f};
  // A tail panel of at most kTailMaxHeads active heads rides along the main panel's phases.
  const bool merged = r.active_heads >= 0 && r.active_heads <= m3ia::tp7::kTailMaxHeads;
  const void *merged_kernel = (f & m3ia::kIaChained) != 0
                                  ? (const void *)&ia_q8_tp7_merged
                                  : (const void *)&ia_q8_tp7_merged_standalone;
  return int(cudaLaunchKernelExC(&cfg, merged ? merged_kernel : (const void *)&ia_q8_dcp8, params));
}

size_t iamoe_q8_attn_qk_pages_bytes() {
  return size_t(m3ia::attn::kQkHeads * m3ia::kD / m3ia::kQkRowsPerPage) * m3ia::kProjPages *
         m3ia::kQkPageBytes;
}
size_t iamoe_q8_attn_wo_pages_bytes() {
  return size_t(m3ia::kOprojCtas) * m3ia::kOprojTilesPerCta * 2 * m3ia::attn::kWoHalfPageBytes;
}
size_t iamoe_q8_idx_pages_bytes() {
  return size_t(m3ia::kIdxProjItemsLocal) * m3ia::kProjPages * m3ia::kIdxProjPageBytes;
}
}
