// Host side of the die-aware MXFP8 forward GEMM: the scale swizzle of both operands, then the GEMM
// as a programmatic dependent launch of the swizzle.

#include "sm100/device/mxfp8_gemm.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "sm100/common/host_utils.hpp"
#include "sm100/kernel/mxfp8_gemm_kernel.cuh"
#include "sm100/kernel/scale_swizzle_kernel.cuh"

namespace minimax::training::ops::gemm::sm100 {
namespace {

using mxfp8::kMxfp8SmemBytes;
using mxfp8::kSfAtomBytes;
using mxfp8::Mxfp8Maps;

constexpr int kScaleVector = 32; // elements of K per E8M0 scale

// Tensor maps of one product. ka = atoms of the scales along K (round_up(K / 32, 4) / 4).
void fill_maps(Mxfp8Maps *mp, Mxfp8GemmArgs const &args) {
  uint64_t const kbytes = (uint64_t)args.k;
  uint64_t const ka = (uint64_t)(((args.k / kScaleVector) + 3) / 4);
  Mxfp8Operand const &a = args.a;
  Mxfp8Operand const &b = args.b;
  {
    cuuint64_t const d[2] = {kbytes, (cuuint64_t)a.rows};
    cuuint64_t const st[1] = {(cuuint64_t)a.ld};
    cuuint32_t const bx[2] = {128, 128};
    check_tensor_map(encode_tiled(&mp->A, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, a.data, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "MXFP8 activation");
  }
  {
    cuuint64_t const d[2] = {kbytes, (cuuint64_t)b.rows};
    cuuint64_t const st[1] = {(cuuint64_t)b.ld};
    cuuint32_t const bx[2] = {128, 128};
    cuuint32_t const by[2] = {128, 64};
    // W: 128-byte L2 promotion (a 256-byte fetch also pulls the next k-tile's line, which the
    // evict-first W stream may lose before its use and which crosses the die-to-die link for the
    // remote half of W)
    check_tensor_map(encode_tiled(&mp->BX, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, b.data, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
                     "MXFP8 weight (half X)");
    check_tensor_map(encode_tiled(&mp->BY, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, b.data, d, st, by,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B),
                     "MXFP8 weight (half Y)");
  }
  {
    uint64_t const rba = (uint64_t)((a.rows + 127) / 128), rbb = (uint64_t)((b.rows + 127) / 128);
    cuuint64_t const da[3] = {128, ka, rba};
    cuuint64_t const db[3] = {128, ka, rbb};
    cuuint64_t const st[2] = {(cuuint64_t)kSfAtomBytes, (cuuint64_t)(ka * kSfAtomBytes)};
    cuuint32_t const b1[3] = {128, 1, 1};
    cuuint32_t const b2[3] = {128, 1, 2};
    check_tensor_map(encode_tiled(&mp->SFA, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, a.swizzled, da, st,
                                  b1, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "MXFP8 activation scales");
    check_tensor_map(encode_tiled(&mp->SFX, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, b.swizzled, db, st,
                                  b2, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "MXFP8 weight scales (half X)");
    check_tensor_map(encode_tiled(&mp->SFY, CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, b.swizzled, db, st,
                                  b1, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B),
                     "MXFP8 weight scales (half Y)");
  }
  {
    cuuint64_t const d[2] = {(cuuint64_t)b.rows, (cuuint64_t)a.rows};
    cuuint64_t const st[1] = {(cuuint64_t)(args.out_ld * 2)};
    cuuint32_t const bx[2] = {64, 64};
    check_tensor_map(encode_tiled(&mp->C, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, args.out, d, st, bx,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE),
                     "MXFP8 output");
  }
  mp->rows = (int)a.rows;
  mp->pad = 0;
}

// One warp task per 128-row block and kSwizzleAtoms atoms of a segment.
void launch_swizzle(Mxfp8GemmArgs const &args, cudaStream_t stream) {
  SwizzleBatch batch{};
  Mxfp8Operand const *operands[2] = {&args.a, &args.b};
  int64_t const cols = args.k / kScaleVector;
  batch.n = 2;
  batch.start[0] = 0;
  for (int i = 0; i < 2; ++i) {
    Mxfp8Operand const &o = *operands[i];
    batch.d[i] = SwizzleSegment{static_cast<uint8_t const *>(o.scale),
                                static_cast<uint32_t *>(o.swizzled), o.rows, cols, o.scale_ld};
    int64_t const rb = (o.rows + 127) / 128;
    int64_t const nk = ((cols + 3) / 4 + kSwizzleAtoms - 1) / kSwizzleAtoms;
    batch.nkb[i] = (int32_t)nk;
    int64_t const next = (int64_t)batch.start[i] + rb * nk;
    if (next > INT32_MAX)
      throw std::runtime_error("MXFP8 scale swizzle: too many row blocks");
    batch.start[i + 1] = (int32_t)next;
  }
  int const total = batch.start[2];
  int const warps_per_block = kSwizzleThreads / kWarpSize;
  scale_swizzle_kernel<<<(unsigned)((total + warps_per_block - 1) / warps_per_block),
                         kSwizzleThreads, 0, stream>>>(batch, total);
  check_cuda(cudaGetLastError(), "MXFP8 scale swizzle launch");
}

} // namespace

Mxfp8GemmLimits mxfp8_gemm_init() {
  DeviceProperties const properties = current_device_properties();
  if (properties.smem_optin_bytes < kMxfp8SmemBytes) {
    throw std::runtime_error("the device's opt-in shared memory per block (" +
                             std::to_string(properties.smem_optin_bytes) +
                             " B) is below the MXFP8 GEMM kernel's " +
                             std::to_string(kMxfp8SmemBytes) + " B");
  }
  void const *kernel = reinterpret_cast<void const *>(&mxfp8::mxfp8_gemm_kernel);
  check_cuda(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMxfp8SmemBytes),
      "cudaFuncSetAttribute(MaxDynamicSharedMemorySize)");
  int const clusters = max_active_clusters(kernel, kThreads, kMxfp8SmemBytes, properties.n_sms);
  return Mxfp8GemmLimits{properties.n_sms, clusters};
}

void launch_mxfp8_gemm(Mxfp8GemmArgs const &args, cudaStream_t stream) {
  Mxfp8Maps maps;
  fill_maps(&maps, args);
  launch_swizzle(args, stream);
  int const M = (int)args.a.rows, N = (int)args.b.rows;
  int const KT = (int)(args.k / 128);
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attributes[2];
  fill_cluster_config(&config, attributes, args.clusters, kThreads, kMxfp8SmemBytes, stream, true);
  check_cuda(cudaLaunchKernelEx(&config, mxfp8::mxfp8_gemm_kernel, maps, M, N, KT, args.sm_table,
                                args.meta, args.ws, args.sms_die1),
             "MXFP8 GEMM launch");
}

} // namespace minimax::training::ops::gemm::sm100
