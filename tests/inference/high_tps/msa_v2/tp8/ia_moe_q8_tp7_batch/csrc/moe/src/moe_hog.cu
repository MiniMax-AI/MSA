// Test-only stand-in for the index kernel's CTAs that still run on rank 0 when the MoE kernel of
// the layer starts: k CTAs that each hold one SM (a dynamic shared-memory request that leaves no
// room for a MoE CTA) for a fixed time, or stream a byte range from global memory at full rate. The
// hog waits for its predecessor grid first and then triggers its dependent's launch, so the MoE
// kernel (its programmatic dependent) starts on the other SMs while the hog runs, and reads the
// epoch words of the predecessor only after they were written.
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int kHogThreads = 1024;

__global__ __launch_bounds__(kHogThreads, 1) void moe_hog_kernel(uint64_t spin_ns,
                                                                 const uint4 *__restrict__ src,
                                                                 uint64_t vecs_per_cta,
                                                                 uint32_t *__restrict__ sink) {
  extern __shared__ __align__(16) uint32_t hog_smem[];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint32_t acc = 0u;
  if (src != nullptr) {
    const uint4 *p = src + uint64_t(blockIdx.x) * vecs_per_cta;
    for (uint64_t i = threadIdx.x; i < vecs_per_cta; i += kHogThreads) {
      uint4 v;
      asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "l"(p + i));
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (spin_ns != 0u && threadIdx.x == 0) {
    uint64_t t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      __nanosleep(256);
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < spin_ns);
  }
  hog_smem[threadIdx.x] = acc;
  __syncthreads();
  // The reads stay live: the sink is written only for a value the loads cannot produce in practice.
  if (threadIdx.x == 0 && hog_smem[kHogThreads - 1] == 0x9e3779b9u && sink != nullptr)
    sink[blockIdx.x] = hog_smem[0];
}

} // namespace

extern "C" {

// k CTAs of kHogThreads threads, each with smem_bytes of dynamic shared memory: spin_ns of
// %globaltimer after the launch trigger (0: none), and / or k x vecs_per_cta 16-B streaming loads
// from src (nullptr: none). pdl != 0: launched as the programmatic dependent of its predecessor.
int tp7b_moe_hog_launch(int k, int smem_bytes, uint64_t spin_ns, const void *src,
                        uint64_t vecs_per_cta, void *sink, int pdl, cudaStream_t stream) {
  if (k <= 0)
    return 0;
  cudaError_t e =
      cudaFuncSetAttribute(moe_hog_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if (e != cudaSuccess)
    return int(e);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(k));
  cfg.blockDim = dim3(kHogThreads);
  cfg.dynamicSmemBytes = size_t(smem_bytes);
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = pdl != 0 ? 1u : 0u;
  const uint4 *s = static_cast<const uint4 *>(src);
  uint32_t *out = static_cast<uint32_t *>(sink);
  return int(cudaLaunchKernelEx(&cfg, moe_hog_kernel, spin_ns, s, vecs_per_cta, out));
}
}
