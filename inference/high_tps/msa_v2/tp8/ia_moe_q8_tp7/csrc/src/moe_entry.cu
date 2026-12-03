// Frozen TP8 MoE implementation and common initialization.
#include "fused.cuh"
#include "ia_m3_proj.cuh"
#include "indexer_bridge.h"
#include "moe_kernel.cuh"
extern "C" int tp7_attention_init(int device);
static_assert(m3ia::kGrid == m3moe::kGrid && m3ia::kBlock == m3moe::kBlock &&
                  m3ia::kBlock == kFusedThreads && m3ia::kConsumerWarps == m3moe::kConsumerWarps,
              "both kernels run the same persistent grid and warp roles");
static_assert(m3ia::kWorld == m3moe::kWorld && m3ia::kQ == m3moe::kQ && m3ia::kQ == 8,
              "one world size; one request of eight tokens per call");
static_assert(kIaEarlyCtas == (m3moe::kGrid - m3moe::moe::kIdleCtaBase) +
                                  m3moe::moe::kSharedGuCtas +
                                  m3moe::kQ * m3moe::moe::kTailCtaInToken,
              "early IA CTAs = MoE CTAs that exit at or before their launch trigger");
// The MoE kernel's view of the IA arena (m3moe::ia) is the IA kernel's layout; the XqAttnReady
// arrival count it waits for is the attention NORM CTA count of this instance.
static_assert(m3moe::ia::kAgNormCtas == m3ia::kQ * m3ia::proj::kNormAttnSlices &&
                  m3moe::ia::kCntReps == m3ia::kCntReps &&
                  m3moe::ia::cnt_rep(m3moe::ia::kCntXqAttnReady, 1) ==
                      m3ia::cnt_rep(m3ia::kCntXqAttnReady, 1) &&
                  m3moe::ia::cnt_rep(m3moe::ia::kCntXqAttnReady, 3) ==
                      m3ia::cnt_rep(m3ia::kCntXqAttnReady, 3) &&
                  m3moe::kQCap == m3ia::kTokensPerRequest,
              "the MoE kernel's view of the IA arena matches the IA layout");

namespace iamoe {
constexpr uint32_t kMoeSmemBytes = m3moe::moe::kDynamicSmemBytes;
// MoE kernel of every rank, one instantiation per (routed-expert format, last layer). kNvfp4: the
// layer's routed experts are NVFP4 pages; otherwise MXFP8 pages (the uniform-route short cut exists
// in this format only). kLast is the instance of the call's last layer (chain_out == 0): the other
// owners' attention-output slices that norm_row stores into attn_out, the TAIL roles that assemble
// the complete hidden / output rows, no launch trigger. Every other layer of a call uses the plain
// instance, where those tests fold to false.
template <bool kNvfp4, bool kLast>
__global__ __launch_bounds__(kFusedThreads,
                             1) void moe_q8(const __grid_constant__ m3moe::MoeArgsMx moe,
                                            int chain_out) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3moe::moe_body<kNvfp4, kLast>(moe, dyn, chain_out);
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
int iamoe_q8_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  using namespace iamoe;
  // Every instantiation receives the dynamic-smem attribute and the co-residency check: the IA
  // kernel and the four MoE instances (format x last layer).
  int rc = tp7_attention_init(device);
  if (!rc)
    rc = tp1_indexer_init();
  rc = rc ? rc : set_smem(moe_q8<false, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<false, true>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, true>, kMoeSmemBytes);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (!rc && !(co_resident(moe_q8<false, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<false, true>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, true>, kMoeSmemBytes, sms)))
    rc = -4;
  if (prev != device)
    cudaSetDevice(prev);
  return rc;
}

int iamoe_q8_launch_moe(const m3moe::MoeArgsMx *moe, int chain_out, cudaStream_t stream) {
  using namespace iamoe;
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(m3ia::kGrid);
  cfg.blockDim = dim3(kFusedThreads);
  cfg.stream = stream;
  cfg.attrs = pdl;
  cfg.dynamicSmemBytes = kMoeSmemBytes;
  cfg.numAttrs = 1u;
  int trigger = chain_out != 0 ? 1 : 0;
  void *moe_params[] = {const_cast<m3moe::MoeArgsMx *>(moe), &trigger};
  // kNvfp4 from the plan's routed-expert format; kLast for the call's last layer.
  const bool last = chain_out == 0;
  const void *kernel =
      moe->nvfp4 != 0
          ? (last ? (const void *)&moe_q8<true, true> : (const void *)&moe_q8<true, false>)
          : (last ? (const void *)&moe_q8<false, true> : (const void *)&moe_q8<false, false>);
  return int(cudaLaunchKernelExC(&cfg, kernel, moe_params));
}
}
