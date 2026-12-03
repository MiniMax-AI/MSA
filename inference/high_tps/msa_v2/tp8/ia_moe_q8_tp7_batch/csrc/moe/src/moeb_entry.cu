// MoE half of a multi-request layer on 8 x B300 (experts split over the eight ranks) for N = 8 B
// tokens: the persistent expert-major kernel (kGrid = 148 CTAs of 384 threads, one per SM) in four
// instances (routed-expert format x last layer of the call), their initialization and the launch.
#include "kernel_entry.h"
#include "moe_expert_major.cuh"

static_assert(m3moe::kGrid == m3ia::kGrid && m3moe::kBlock == m3ia::kBlock &&
                  m3moe::kWorld == m3ia::kWorld && m3moe::kGrid == m3batch::kGrid &&
                  m3moe::kWorld == m3batch::kWorld && m3moe::kNCap == m3batch::kNCap,
              "the MoE kernel runs the layer's persistent grid on the node's eight ranks");

namespace m3moe {

// kNvfp4: the layer's routed experts are NVFP4 pages (sparse layers), otherwise MXFP8 pages (the
// dense-FFN layers). kLast: the instance of the call's last layer (chain_out == 0), which stores
// the other owners' attention-output slices into attn_out, runs the TAIL tasks and withholds the
// launch trigger; every other layer of a call uses the plain instance.
template <bool kNvfp4, bool kLast>
__global__ __launch_bounds__(kBlock, 1) void moeb_q8_tp7(const __grid_constant__ MoeArgsMx moe,
                                                         int chain_out) {
  extern __shared__ __align__(128) uint8_t dyn[];
  moeb::moeb_body<kNvfp4, kLast>(moe, dyn, chain_out);
}

namespace {

constexpr uint32_t kSmemBytes = moeb::kDynamicSmemBytes;

template <typename Kernel> int set_smem(Kernel kernel) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              int(kSmemBytes)) == cudaSuccess
             ? 0
             : -2;
}

// Every CTA of the persistent grid must be resident at once (the phases spin on each other): 0 when
// the device holds the grid, -2 when the occupancy query fails, -4 when the grid does not fit.
template <typename Kernel> int co_resident(Kernel kernel, int sms) {
  int per_sm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kBlock, kSmemBytes) !=
      cudaSuccess)
    return -2;
  return per_sm * sms >= kGrid ? 0 : -4;
}

const void *kernel_of(bool nvfp4, bool last) {
  return nvfp4 ? (last ? (const void *)&moeb_q8_tp7<true, true>
                       : (const void *)&moeb_q8_tp7<true, false>)
               : (last ? (const void *)&moeb_q8_tp7<false, true>
                       : (const void *)&moeb_q8_tp7<false, false>);
}

} // namespace
} // namespace m3moe

extern "C" {

// Dynamic shared-memory attribute and co-residency check of every instance on `device`.
// 0: ready; -2: the device could not be selected or queried, or it refused the attribute;
// -4: the persistent grid cannot be co-resident. The caller's device is restored.
int tp7b_moe_init(int device) {
  using namespace m3moe;
  int prev = -1;
  if (cudaGetDevice(&prev) != cudaSuccess)
    return -2;
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -2;
  int rc = set_smem(moeb_q8_tp7<false, false>);
  rc = rc ? rc : set_smem(moeb_q8_tp7<false, true>);
  rc = rc ? rc : set_smem(moeb_q8_tp7<true, false>);
  rc = rc ? rc : set_smem(moeb_q8_tp7<true, true>);
  int sms = 0;
  if (!rc && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess)
    rc = -2;
  rc = rc ? rc : co_resident(moeb_q8_tp7<false, false>, sms);
  rc = rc ? rc : co_resident(moeb_q8_tp7<false, true>, sms);
  rc = rc ? rc : co_resident(moeb_q8_tp7<true, false>, sms);
  rc = rc ? rc : co_resident(moeb_q8_tp7<true, true>, sms);
  if (prev != device)
    cudaSetDevice(prev);
  return rc;
}

// One MoE layer launch. chain_out != 0: the layer has a successor on the stream (the kernel
// triggers its launch and skips the TAIL tasks); pdl != 0: programmatic stream serialization (the
// kernel is the programmatic dependent of its predecessor; pdl == 0 is used by the MoE-only test
// binding, which launches the layer without an attention predecessor). The instance follows the
// plan's routed-expert format (moe->nvfp4) and chain_out.
int tp7b_moe_launch_ex(const m3moe::MoeArgsMx *moe, int chain_out, int pdl, cudaStream_t stream) {
  using namespace m3moe;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kGrid);
  cfg.blockDim = dim3(kBlock);
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.dynamicSmemBytes = kSmemBytes;
  cfg.numAttrs = pdl != 0 ? 1u : 0u;
  int trigger = chain_out != 0 ? 1 : 0;
  void *params[] = {const_cast<MoeArgsMx *>(moe), &trigger};
  return int(cudaLaunchKernelExC(&cfg, kernel_of(moe->nvfp4 != 0, chain_out == 0), params));
}

// The stack's launch: always the programmatic dependent of the layer's receive call.
int tp7b_moe_launch(const m3moe::MoeArgsMx *moe, int chain_out, cudaStream_t stream) {
  return tp7b_moe_launch_ex(moe, chain_out, 1, stream);
}
}
