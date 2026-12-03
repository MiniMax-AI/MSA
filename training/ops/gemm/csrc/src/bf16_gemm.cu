// Host side of the BF16 die-aware GEMM: the kernel instantiations of dgrad and wgrad, their
// one-time setup and the launch of one call. The tensor maps are encoded on the host for every call
// and passed by value.

#include "sm100/device/bf16_gemm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "sm100/common/bf16_gemm_config.hpp"
#include "sm100/common/host_utils.hpp"
#include "sm100/kernel/bf16_gemm_kernel.cuh"

namespace minimax::training::ops::gemm::sm100 {
namespace {

template <int kKind, bool kKSplitCells> void const *bf16_kernel() {
  return reinterpret_cast<void const *>(&bf16_gemm_kernel<kKind, kKSplitCells, kDenseOperands>);
}

template <int kKind, bool kKSplitCells>
cudaError_t launch_variant(cudaLaunchConfig_t const *config, DensePlanOperands const &ops, int M,
                           int N, int K, Bf16GemmArgs const &args, int mode3d) {
  return cudaLaunchKernelEx(config, bf16_gemm_kernel<kKind, kKSplitCells, kDenseOperands>, ops, M,
                            N, K, args.sm_table, args.meta, args.ws, args.sms_die1, mode3d,
                            args.scratch);
}

} // namespace

int bf16_inline_meta_capacity() { return kInlineMetaInts; }

Bf16GemmLimits bf16_gemm_init() {
  DeviceProperties const properties = current_device_properties();
  if (properties.smem_optin_bytes < kBf16GemmSmemBytes + kBf16GemmStaticSmemReserve) {
    throw std::runtime_error(
        "the device's opt-in shared memory per block (" +
        std::to_string(properties.smem_optin_bytes) + " B) is below the BF16 GEMM kernel's " +
        std::to_string(kBf16GemmSmemBytes + kBf16GemmStaticSmemReserve) + " B");
  }
  void const *kernels[4] = {bf16_kernel<kDgrad, false>(), bf16_kernel<kWgrad, false>(),
                            bf16_kernel<kDgrad, true>(), bf16_kernel<kWgrad, true>()};
  int max_clusters = 0;
  for (int i = 0; i < 4; ++i) {
    check_cuda(cudaFuncSetAttribute(kernels[i], cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kBf16GemmSmemBytes),
               "cudaFuncSetAttribute(MaxDynamicSharedMemorySize)");
    // The smallest occupancy over the variants (same shared memory; their register use differs).
    int const clusters =
        max_active_clusters(kernels[i], kThreads, kBf16GemmSmemBytes, properties.n_sms);
    max_clusters = (i == 0) ? clusters : std::min(max_clusters, clusters);
  }
  return Bf16GemmLimits{properties.n_sms, max_clusters, properties.l2_bytes};
}

void launch_bf16_gemm(Bf16GemmArgs const &args, cudaStream_t stream) {
  bool const wgrad = args.kind == kWgrad;
  // GEMM terms (in both kinds b.rows == K):
  //   dgrad: M = a.rows (T), K = a.cols (N_out), N = b.cols (K_in); b = W [N_out, K_in]; c = dX [M,
  //   N] wgrad: K = a.rows (T), M = a.cols (N_out), N = b.cols (K_in); b = x [T, K_in]; c =
  //   main_grad [M, N]
  int64_t const M = wgrad ? args.a.cols : args.a.rows;
  int64_t const K = wgrad ? args.a.rows : args.a.cols;
  int64_t const N = args.b.cols;
  // Tensor maps of this call. globalDim = {extent of the contiguous dimension, rows} = the true
  // extents; row stride = ld * element size. cuTensorMapEncodeTiled requires the CUtensorMap object
  // to be 64-B aligned.
  alignas(64) CUtensorMap A_tmap, B_tmap, C_tmap, Bq_tmap;
  CUtensorMapL2promotion const promo = CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  // tensor-map layout of the launch: kMode3dA, kMode3dB, kMode3dB4 (bf16_gemm_config.hpp)
  int mode3d = 0;
  if (!wgrad) {
    // dgrad: A = dY, dims {N_out = K, T = M}, box {64, 128} (K-major, 16 KB per box). B = W, dims
    //        {K_in = N, N_out = K}, box {64, 64} (N-major, two boxes of 8 KB per k-tile), or its
    //        3-D view when N is a multiple of 64 and the driver accepts that map. C = dX, dims
    //        {K_in = N, T = M}, BF16, box {64, 64} for the TMA store.
    check_tensor_map(encode_2d(&A_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, args.a.ptr, (uint64_t)K,
                               (uint64_t)M, (uint64_t)args.a.ld * 2, 64, 128, promo),
                     "dY");
  } else {
    // wgrad: A = dY, dims {N_out = M, T = K}, box {64, 64} (M-major, two boxes of 8 KB per k-tile:
    //        the M elements [64 g, 64 g + 64) of a CTA's 128 land at A_smem + g * 8192), or its 3-D
    //        view when M is a multiple of 64 and the driver accepts that map.
    if ((M % 64) == 0 && encode_3d_mn(&A_tmap, args.a.ptr, (uint64_t)K, (uint64_t)M,
                                      (uint64_t)args.a.ld * 2) == CUDA_SUCCESS) {
      mode3d |= kMode3dA;
    } else {
      check_tensor_map(encode_2d(&A_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, args.a.ptr, (uint64_t)M,
                                 (uint64_t)K, (uint64_t)args.a.ld * 2, 64, 64, promo),
                       "dY");
    }
  }
  // B is N-major in both kinds: W [N_out, K_in] (dgrad) or x [T, K_in] (wgrad), dims {K_in = N, K}.
  if ((N % 64) == 0 && encode_3d_mn(&B_tmap, args.b.ptr, (uint64_t)K, (uint64_t)N,
                                    (uint64_t)args.b.ld * 2) == CUDA_SUCCESS) {
    mode3d |= kMode3dB;
    // quarter pieces load 64-column boxes: a 2-D map of the same tensor (a box of the 3-D view has
    // 128 columns)
    check_tensor_map(encode_2d(&Bq_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, args.b.ptr, (uint64_t)N,
                               (uint64_t)K, (uint64_t)args.b.ld * 2, 64, 64, promo),
                     "B quarter view");
  } else {
    check_tensor_map(encode_2d(&B_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, args.b.ptr, (uint64_t)N,
                               (uint64_t)K, (uint64_t)args.b.ld * 2, 64, 64, promo),
                     "B");
    Bq_tmap = B_tmap; // the kernel takes the 2-D map itself for quarter pieces
  }
  if (!wgrad) {
    check_tensor_map(encode_2d(&C_tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, args.c.ptr, (uint64_t)N,
                               (uint64_t)M, (uint64_t)args.c.ld * 2, 64, 64),
                     "dX");
  } else {
    // C = main_grad, dims {K_in = N, N_out = M}, FLOAT32, box {32, 128} for the TMA reduce-add (32
    // fp32 = 128 B = the swizzle span). The data type is CU_TENSOR_MAP_DATA_TYPE_FLOAT32, not its
    // FTZ variant: the map does not request that the reduce-add flush subnormal values to zero.
    check_tensor_map(encode_2d(&C_tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, args.c.ptr, (uint64_t)N,
                               (uint64_t)M, (uint64_t)args.c.ld * 4, kWgradSubtileCols, 128),
                     "main_grad");
  }
  // 4-chunk view {64, 64, 4} of B: both N halves' k-tiles of a CTA in one box (remapped full units,
  // load_xy in the kernel). It needs the 3-D view of B and at least 256 columns; otherwise B4_tmap
  // stays a copy of B_tmap and the kernel does not use it.
  alignas(64) CUtensorMap B4_tmap = B_tmap;
  if ((mode3d & kMode3dB) && N >= 256 &&
      encode_3d_mn(&B4_tmap, args.b.ptr, (uint64_t)K, (uint64_t)N, (uint64_t)args.b.ld * 2, 4) ==
          CUDA_SUCCESS)
    mode3d |= kMode3dB4;
  // The launch parameters: the tensor maps and, without a device plan, the plan itself.
  static_assert(sizeof(DensePlanOperands) + 64 <= 32764, "dense launch parameters exceed 32 KB");
  DensePlanOperands ops;
  static_cast<DenseOperands &>(ops) = DenseOperands{A_tmap, B_tmap, C_tmap, Bq_tmap, B4_tmap};
  if (args.meta == nullptr) {
    if (args.inline_meta == nullptr || args.inline_count <= 0 ||
        args.inline_count > kInlineMetaInts)
      throw std::runtime_error(
          "BF16 GEMM launch needs a device plan or an inline plan of at most " +
          std::to_string(kInlineMetaInts) + " entries");
    std::memcpy(ops.meta, args.inline_meta, sizeof(int32_t) * args.inline_count);
    if (args.inline_count < kInlineMetaInts)
      std::memset(ops.meta + args.inline_count, 0,
                  sizeof(int32_t) * (kInlineMetaInts - args.inline_count));
  }
  // Launch on the caller's stream. The variant is selected by kind and by the presence of the
  // K-split scratch buffer (dgrad K-part tails, or deterministic two-die K-split wgrad).
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, args.clusters, kThreads, kBf16GemmSmemBytes, stream);
  cudaError_t status;
  if (wgrad) {
    if (args.scratch != nullptr) {
      status = launch_variant<kWgrad, true>(&config, ops, (int)M, (int)N, (int)K, args, mode3d);
    } else {
      status = launch_variant<kWgrad, false>(&config, ops, (int)M, (int)N, (int)K, args, mode3d);
    }
  } else if (args.scratch != nullptr) {
    status = launch_variant<kDgrad, true>(&config, ops, (int)M, (int)N, (int)K, args, mode3d);
  } else {
    status = launch_variant<kDgrad, false>(&config, ops, (int)M, (int)N, (int)K, args, mode3d);
  }
  check_cuda(status, "BF16 GEMM launch");
}

} // namespace minimax::training::ops::gemm::sm100
